import json
import re
from pathlib import Path

from model_retry import post_vote

def judge_images(predicted, reference):
    from gpt4_visual_judge import PROMPT_ORIGIN
    profile=json.loads((Path(__file__).resolve().parents[1]/'gpt-route.json').read_text())
    content=[{'type':'input_text','text':PROMPT_ORIGIN}]
    content.extend({'type':'input_image','image_url':'data:image/png;base64,'+image} for image in (predicted,reference))
    votes=[]
    for index in range(1,4):
        path=Path(f'visual-vote-{index}.json')
        if path.is_file():
            votes.append(json.loads(path.read_text()))
            continue
        payload={'model':'gpt-6.2-sol','input':[{'role':'user','content':content}],
                 'max_output_tokens':3500,'temperature':0.2,'top_p':0.95}
        url, data = post_vote([(profile['url'], Path(profile['key_file']))], payload)
        if data.get('model')!='gpt-6.2-sol':
            raise ValueError('Unexpected visual judge model')
        text='\n'.join(c['text'] for item in data.get('output',[]) for c in item.get('content',[]) if c.get('type')=='output_text')
        score=re.search(r'\[FINAL SCORE\]: (\d{1,3})',text)
        if score is None or not 0<=int(score[1])<=100:
            raise ValueError('Visual judge did not return a valid final score')
        vote={'model':data['model'],'route':profile['url'],'response_id':data['id'],'text':text,'score':int(score[1]),
              'sampling':{k:payload[k] for k in ('temperature','top_p') if k in payload}}
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(vote,indent=2))
        tmp.replace(path)
        votes.append(vote)
    if len({v['response_id'] for v in votes})!=3 or any(v['model']!='gpt-6.2-sol' for v in votes):
        raise ValueError('Visual votes require three distinct responses from the configured judge')
    return [v['text'] for v in votes],sum(v['score'] for v in votes)/3
