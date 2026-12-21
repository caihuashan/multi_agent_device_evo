import gzip
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import urllib.error

from dual_evo import model_retry as mr
from dual_evo.copilot_proxy import copilot_chat_completion, FIXED_PROPOSAL_MODEL
from dual_evo.dsh_screening import failure_kind, quarantine, RequestFailed, retry_infrastructure


def http(status, body=b'', headers=None):
    return urllib.error.HTTPError("http://example.invalid", status, "error", headers or {}, io.BytesIO(body))


def event(message, code='PI_AI_ERROR', **kwargs):
    return {"event":{"type":"turn/end","data":{"reason":{"kind":"error",
            "error":{"code":code,"message":message, **kwargs}}}}}


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.enterContextCompat(patch.dict(os.environ, {"DUALEVO_MODEL_RETRIES":"3","SAB_DEADLINE":""}))
        self.sleep = self.enterContextCompat(patch.object(mr.time, 'sleep'))
        self.enterContextCompat(patch.object(mr.random, 'uniform', side_effect=lambda a,b:b/2))

    def enterContextCompat(self, ctx):
        self.addCleanup(ctx.stop)
        return ctx.start()

    def test_retry_cap_ids_and_delays(self):
        for status in mr.RETRYABLE:
            self.sleep.reset_mock()
            send = Mock(side_effect=[http(status, b'private') for _ in range(4)])
            with self.assertLogs(mr.LOG, 'WARNING') as logs, self.assertRaises(mr.ModelCallError):
                mr.model_call(send, role="test", timeout_s=10)
            self.assertNotIn('private', str(logs.output))
            self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [3,6,12])
            headers = [call.args[1] for call in send.call_args_list]
            self.assertEqual(len(set(h["X-Request-ID"] for h in headers)), 1)
            self.assertEqual(len(set(h["X-Attempt-ID"] for h in headers)), 4)
            self.assertEqual(send.call_count, 4)

    def test_after_and_network(self):
        send = Mock(side_effect=[http(429, headers={'Retry-After':'13'}), TimeoutError(),
                                 urllib.error.URLError(ConnectionResetError()), 42])
        self.assertEqual(mr.model_call(send,role="test",timeout_s=90),42)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [13,6,12])
        with patch.object(mr.time,'time',return_value=0):
            self.assertEqual(mr.retry_after('Thu, 01 Jan 1970 00:00:11 GMT'),11)
        self.assertEqual(mr.retry_after('bad date'),0)

    def test_permanent_deadline_or_disabled(self):
        for status in (400,401,403,404,422):
            send=Mock(side_effect=http(status))
            with self.assertRaises(mr.ModelCallError):
                mr.model_call(send, role="test",timeout_s=9)
            self.assertEqual(send.call_count,1)
        send=Mock(side_effect=http(502))
        with self.assertRaises(mr.ModelCallError):
            mr.model_call(send,role="test",timeout_s=9,deadline=mr.time.time()+1)
        with patch.dict(os.environ,{"DUALEVO_MODEL_RETRIES":"0"}), self.assertRaises(mr.ModelCallError):
            mr.model_call(send,role="test",timeout_s=9)
        self.assertEqual(send.call_count,2)
        self.sleep.assert_not_called()

    def test_chat_and_responses_one_budget(self):
        result=json.dumps({"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}).encode()
        with patch("urllib.request.urlopen", side_effect=[http(408),http(400,b"unsupported_api_for_model"),
                                                          http(503),io.BytesIO(result)]) as post:
            out=copilot_chat_completion(base_url="http://test.invalid/v1",api_key="dummy",
                                         model=FIXED_PROPOSAL_MODEL,messages=[])
        self.assertEqual(out["choices"][0]["message"]["content"],"ok")
        reqs = [call.args[0] for call in post.call_args_list]
        self.assertEqual([x.full_url.split('/')[-1] for x in reqs],
                         ['completions','completions','responses','responses'])
        self.assertEqual(len(set(x.get_header('X-request-id') for x in reqs)),1)
        self.assertEqual(reqs[2].data,reqs[3].data)

    def test_astra_uses_responses_directly(self):
        result = {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'ok'}]}]}
        messages = [{'role': 'user', 'content': 'test'}]
        base = 'http://127.0.0.1:4141/v1'
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(result).encode())) as post:
            reply = copilot_chat_completion(base_url=base, api_key='placeholder', model='gpt-6.3-astra',
                                            messages=messages, max_tokens=256)
        post.assert_called_once()
        request = post.call_args.args[0]
        self.assertEqual(request.full_url, base+'/responses')
        self.assertEqual(json.loads(request.data), {'model': 'gpt-6.3-astra', 'input': messages, 'max_output_tokens': 256})
        self.assertEqual(reply['choices'][0]['message']['content'], 'ok')

    def test_visual_vote(self):
        try:
            import requests
        except ImportError:
            self.skipTest('optional requests')
        def response(status, body):
            r=requests.Response()
            r.status_code=status
            r._content=body
            r._content_consumed=True
            return r
        key=Mock()
        key.read_text.return_value='dummy'
        payload={'temperature':0.2,'top_p':0.95}
        with patch.object(requests,'post',side_effect=[response(400,b'temperature'),
                response(408,b''),response(200,b'{"id":"vote3"}')]) as post:
            _,data=mr.post_vote([("http://test.invalid",key)],payload)
        self.assertEqual(data['id'],'vote3')
        self.assertEqual(payload,{})
        self.assertEqual(post.call_count,3)

    def test_classifier(self):
        for msg in ('OpenAI API error (408): 408 status code (no body)',
                    '408 status code (no body)', 'HTTP Error 408: request timeout',
                    'websocket ended without a terminal response'):
            self.assertEqual(failure_kind([event(msg)]),'infra_error')
        self.assertEqual(failure_kind([event('',statusCode=408)]),'infra_error')
        self.assertEqual(failure_kind([event('HTTP 408')],timeout=True),'task_timeout')
        self.assertEqual(failure_kind([event('HTTP 401', code='TRANSPORT')]),'auth_error')
        self.assertEqual(failure_kind([event('',status=403)]),'auth_error')
        self.assertIsNone(failure_kind([event('model produced 408 rows')]))
        self.assertIsNone(failure_kind([event('API error (400): invalid')]))
        self.assertIsNone(failure_kind([{'event':{'type':'tool/result','data':'HTTP 408'}}]))

    def test_no_whole_episode_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            for handled, prefix in ((True,[]),(False,[{"event":{"type":"tool/call"}}])):
                rows=prefix+[event('HTTP 408')]
                run=Mock(side_effect=lambda:quarantine(folder,'run',rows,request_handled=handled))
                with self.assertRaises(RequestFailed):
                    retry_infrastructure(run,pause=self.sleep)
                self.assertEqual(run.call_count,1)
                with gzip.open(Path(folder)/'infrastructure-errors/run.json.gz') as f:
                    self.assertEqual(json.load(f),rows)
                self.sleep.assert_not_called()

    def test_offline_builder_protects_existing_runs(self):
        import runpy
        build = runpy.run_path(str(Path(__file__).resolve().parents[1] /
            'deploy/model_retry_v1/build_adapter.py'))['build']
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'source'
            source.mkdir()
            live = base / 'live'
            (live / 'experiment').mkdir(parents=True)
            for dest in (source, source / 'subdir', live / 'adapter',
                         live / 'nested' / 'adapter'):
                with self.assertRaises(ValueError):
                    build(source, dest, base)
            for f in ('runner.py','grade.py','recovery.py','relay.mjs'):
                (source / f).write_text('custom_settings')
            with self.assertRaisesRegex(ValueError, 'Unrecognized relay'):
                build(source, base / 'new', base)
            self.assertFalse((base / 'new').exists())

    def test_visual_judge_reuses_cached_votes(self):
        import runpy
        import sys
        import types
        script=Path(__file__).resolve().parents[1] / 'deploy/scienceagentbench/grader.py'
        judge=runpy.run_path(str(script))['judge_images']
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,
                {'gpt4_visual_judge':types.SimpleNamespace(PROMPT_ORIGIN='dummy')}):
            root = Path(tmp)
            judge.__globals__['WORK'] = root
            judge.__globals__['HERE'] = root
            for i in (1,2):
                (root/f'visual-vote-{i}.json').write_text(json.dumps({
                    'model':'gpt-6.2-sol','score':60,'text':'ok','response_id':str(i)}))
            with patch.object(mr, 'post_vote', side_effect=mr.ModelCallError()) as post:
                with self.assertRaises(mr.ModelCallError):
                    judge('a','b')
                post.assert_called_once()
            data={'model':'gpt-6.2-sol','id':'3','output':[{'content':[
                {'type':'output_text','text':'[FINAL SCORE]: 90'}]}]}
            with patch.object(mr, 'post_vote', return_value=('mock', data)) as post:
                self.assertEqual(judge('a','b')[1], 70)
                self.assertEqual(judge('a','b')[1], 70)
                post.assert_called_once()
