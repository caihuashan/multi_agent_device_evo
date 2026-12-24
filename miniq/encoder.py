def install_sensor(side,sign,mount,thick,dim,part,layer,box,cyl):
    name = 'ENC_'+side
    top = -thick
    pcb = dim('encoder.pcb')
    bottom = top-pcb
    radius = dim('encoder.pitch')/2
    tail,nose = dim('encoder.tail'),dim('encoder.nose')
    width = dim('encoder.width')
    socket = dim('encoder.socket')
    sensor = dim('encoder.sensor')
    part(name,'SEN0116 · '+('左' if side=='L' else '右'),[mount,0,top],[0,0,-22],
         'BRACKET_'+side,'底面共用压架螺丝 · 方向及尺寸待核',
         'encoder.pcb encoder.pitch encoder.hole encoder.width encoder.tail encoder.nose encoder.tongue encoder.socket encoder.sensor')
    def point(offset,lateral,level):
        return [mount+sign*offset,sign*lateral,level]
    middle = top-pcb/2
    board = [box(point((3-tail)/2,0,middle),tail+3,width,pcb),
             box(point(nose/2,0,middle),nose,dim('encoder.tongue'),pcb)]
    cuts = [box(point(-tail,0,middle),5.6,12,pcb+2)]
    for row in (-1,1):
        center = point(0,row*radius,middle)
        board.append(cyl(center,7.2,pcb))
        cuts.append(cyl(center,dim('encoder.hole'),pcb+2))
    layer(name,'25303a',board,cuts)
    for row in (-1,1):
        layer(name,'ede5d2',[box(point(5-tail,9*row,bottom-socket/2),9,5,socket)],
              [box(point(5-tail,9*row,bottom-socket+1),7.8,3.6,3)])
        for index in (-1,0,1):
            layer(name,'dba44d',[box(point(5-tail+index*2.54,9*row,bottom-socket+1.25),.55,.55,2.5)])
        layer(name,'11141a',[box(point(nose-2.4,row*4,top+sensor/2),3.2,4,sensor)])
        for offset in (-.9,.9):
            layer(name,'677b85',[box(point(nose-2.4,row*4+offset,top+sensor+.05),1.6,1.1,.1)])
        layer(name,'b6c3cf',[cyl(point(9,row*4,top+.6),3.6,1.2)],
              [box(point(9,row*4,top+1.2),2.8,.55,.6)])
