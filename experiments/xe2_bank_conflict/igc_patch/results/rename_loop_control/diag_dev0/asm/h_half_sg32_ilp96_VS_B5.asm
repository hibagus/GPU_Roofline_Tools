L0:
(W)     mov (16|M0)              r127.0<1>:ud  0x0:ud                             
(W)     and (1|M0)               r127.2<1>:ud  r0.0<0;1,0>:ud    0xFFFFFFC0:ud             
(W)     and (1|M0)               r127.0<1>:uw  r0.4<0;1,0>:uw    0xFF:uw             
(W)     add (1|M0)               r127.2<1>:ud  r127.2<0;1,0>:ud  0x20:ud              {I@2}
(W)     add (1|M0)               r127.2<1>:ud  r127.2<0;1,0>:ud  0x0:ud              {I@1}
(W)     mad (1|M0)               r127.0<1>:ud  r127.2<0;0>:ud    r127.0<0;0>:uw    0x40:uw              {I@1}
(W)     mov (8|M0)               r2.0<1>:ud    r1.0<1;1,0>:ud                  
(W)     send.ugm (1|M0)          r1       r127  null:0  0xFF000000            0x6219D500           {A@1,$0} // wr:1+0, rd:1; load.ugm.d32x16t.a32.ca.cc.bti[255]
(W)     and (1|M0)               r127.0<1>:ud  r0.0<0;1,0>:ud    0xFFFFFFC0:ud              {$0.src}
(W)     add (1|M0)               r127.0<1>:ud  r127.0<0;1,0>:ud  0x0:ud              {I@1}
(W)     send.ugm (1|M0)          r3       r127  null:0  0xFF000000            0x6219C500           {I@1,$1} // wr:1+0, rd:1; load.ugm.d32x8t.a32.ca.cc.bti[255]
(W)     mov (16|M0)              r16.0<1>:ud   r0.0<1;1,0>:ud                  
(W)     or (1|M0)                cr0.0<1>:ud   cr0.0<0;1,0>:ud   0x400004C0:ud              {A@1}
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r16.2<0;1,0>:uw  {A@1}
(W)     macl (1|M0)              r6.0<1>:ud    r2.3<0;1,0>:ud    r16.1<0;1,0>:ud 
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r16.2<0;1,0>:uw 
(W)     mach (1|M0)              r4.0<1>:d     r2.3<0;1,0>:ud    r16.1<0;1,0>:ud 
(W)     cmp (32|M0)   (eq)f1.0   null<1>:d     r3.3<0;1,0>:d     0:w               {$1.dst}
(W)     mov (1|M0)               r6.1<1>:d     r4.0<0;1,0>:d                    {I@2}
        mov (16|M0)              r4.0<4>:uw    r1.0<1;1,0>:uw                   {$0.dst}
        add (16|M0)              r10.0<1>:q    r6.0<0;1,0>:q     r4.0<4;1,0>:uw   {I@1}
        mov (16|M16)             r4.0<4>:uw    r1.16<1;1,0>:uw                 
        add (16|M16)             r8.0<1>:q     r6.0<0;1,0>:q     r4.0<4;1,0>:uw   {I@1}
        add (16|M0)              r6.0<1>:q     r10.0<1;1,0>:q    r2.0<0;1,0>:ud  
        add (16|M16)             r4.0<1>:q     r8.0<1;1,0>:q     r2.0<0;1,0>:ud   {I@2}
        shl (16|M0)              r14.0<1>:q    r6.0<1;1,0>:q     1:w               {Compacted,I@2}
        shl (16|M16)             r12.0<1>:q    r4.0<1;1,0>:q     1:w               {Compacted,I@2}
        add (16|M0)              r4.0<1>:q     r14.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        add (16|M16)             r6.0<1>:q     r12.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        send.ugm (32|M0)         r8       r4  null:0  0x0            0x08200B80           {I@1,$2} // wr:4+0, rd:2; load.ugm.d16u32.a64
        mov (32|M0)              r2.0<1>:uw    r8.0<2;1,0>:uw                   {$2.dst}
        add (32|M0)              r111.0<1>:hf  r2.0<1;1,0>:hf    1.0:hf              {I@1}
        add (32|M0)              r110.0<1>:hf  r2.0<1;1,0>:hf    2.0:hf             
        add (32|M0)              r109.0<1>:hf  r2.0<1;1,0>:hf    3.0:hf             
        add (32|M0)              r108.0<1>:hf  r2.0<1;1,0>:hf    4.0:hf             
        add (32|M0)              r107.0<1>:hf  r2.0<1;1,0>:hf    5.0:hf             
        add (32|M0)              r106.0<1>:hf  r2.0<1;1,0>:hf    6.0:hf             
        add (32|M0)              r105.0<1>:hf  r2.0<1;1,0>:hf    7.0:hf             
        add (32|M0)              r104.0<1>:hf  r2.0<1;1,0>:hf    8.0:hf             
        add (32|M0)              r103.0<1>:hf  r2.0<1;1,0>:hf    9.0:hf             
        add (32|M0)              r102.0<1>:hf  r2.0<1;1,0>:hf    10.0:hf             
        add (32|M0)              r101.0<1>:hf  r2.0<1;1,0>:hf    11.0:hf             
        add (32|M0)              r100.0<1>:hf  r2.0<1;1,0>:hf    12.0:hf             
        add (32|M0)              r99.0<1>:hf   r2.0<1;1,0>:hf    13.0:hf             
        add (32|M0)              r98.0<1>:hf   r2.0<1;1,0>:hf    14.0:hf             
        add (32|M0)              r97.0<1>:hf   r2.0<1;1,0>:hf    15.0:hf             
        add (32|M0)              r96.0<1>:hf   r2.0<1;1,0>:hf    16.0:hf             
        add (32|M0)              r95.0<1>:hf   r2.0<1;1,0>:hf    17.0:hf             
        add (32|M0)              r94.0<1>:hf   r2.0<1;1,0>:hf    18.0:hf             
        add (32|M0)              r93.0<1>:hf   r2.0<1;1,0>:hf    19.0:hf             
        add (32|M0)              r92.0<1>:hf   r2.0<1;1,0>:hf    20.0:hf             
        add (32|M0)              r91.0<1>:hf   r2.0<1;1,0>:hf    21.0:hf             
        add (32|M0)              r90.0<1>:hf   r2.0<1;1,0>:hf    22.0:hf             
        add (32|M0)              r89.0<1>:hf   r2.0<1;1,0>:hf    23.0:hf             
        add (32|M0)              r88.0<1>:hf   r2.0<1;1,0>:hf    24.0:hf             
        add (32|M0)              r87.0<1>:hf   r2.0<1;1,0>:hf    25.0:hf             
        add (32|M0)              r86.0<1>:hf   r2.0<1;1,0>:hf    26.0:hf             
        add (32|M0)              r85.0<1>:hf   r2.0<1;1,0>:hf    27.0:hf             
        add (32|M0)              r84.0<1>:hf   r2.0<1;1,0>:hf    28.0:hf             
        add (32|M0)              r83.0<1>:hf   r2.0<1;1,0>:hf    29.0:hf             
        add (32|M0)              r82.0<1>:hf   r2.0<1;1,0>:hf    30.0:hf             
        add (32|M0)              r81.0<1>:hf   r2.0<1;1,0>:hf    31.0:hf             
        add (32|M0)              r80.0<1>:hf   r2.0<1;1,0>:hf    32.0:hf             
        add (32|M0)              r79.0<1>:hf   r2.0<1;1,0>:hf    33.0:hf             
        add (32|M0)              r78.0<1>:hf   r2.0<1;1,0>:hf    34.0:hf             
        add (32|M0)              r77.0<1>:hf   r2.0<1;1,0>:hf    35.0:hf             
        add (32|M0)              r76.0<1>:hf   r2.0<1;1,0>:hf    36.0:hf             
        add (32|M0)              r75.0<1>:hf   r2.0<1;1,0>:hf    37.0:hf             
        add (32|M0)              r74.0<1>:hf   r2.0<1;1,0>:hf    38.0:hf             
        add (32|M0)              r73.0<1>:hf   r2.0<1;1,0>:hf    39.0:hf             
        add (32|M0)              r72.0<1>:hf   r2.0<1;1,0>:hf    40.0:hf             
        add (32|M0)              r71.0<1>:hf   r2.0<1;1,0>:hf    41.0:hf             
        add (32|M0)              r70.0<1>:hf   r2.0<1;1,0>:hf    42.0:hf             
        add (32|M0)              r69.0<1>:hf   r2.0<1;1,0>:hf    43.0:hf             
        add (32|M0)              r68.0<1>:hf   r2.0<1;1,0>:hf    44.0:hf             
        add (32|M0)              r67.0<1>:hf   r2.0<1;1,0>:hf    45.0:hf             
        add (32|M0)              r66.0<1>:hf   r2.0<1;1,0>:hf    46.0:hf             
        add (32|M0)              r65.0<1>:hf   r2.0<1;1,0>:hf    47.0:hf             
        add (32|M0)              r64.0<1>:hf   r2.0<1;1,0>:hf    48.0:hf             
        add (32|M0)              r63.0<1>:hf   r2.0<1;1,0>:hf    49.0:hf             
        add (32|M0)              r62.0<1>:hf   r2.0<1;1,0>:hf    50.0:hf             
        add (32|M0)              r61.0<1>:hf   r2.0<1;1,0>:hf    51.0:hf             
        add (32|M0)              r60.0<1>:hf   r2.0<1;1,0>:hf    52.0:hf             
        add (32|M0)              r59.0<1>:hf   r2.0<1;1,0>:hf    53.0:hf             
        add (32|M0)              r58.0<1>:hf   r2.0<1;1,0>:hf    54.0:hf             
        add (32|M0)              r57.0<1>:hf   r2.0<1;1,0>:hf    55.0:hf             
        add (32|M0)              r56.0<1>:hf   r2.0<1;1,0>:hf    56.0:hf             
        add (32|M0)              r55.0<1>:hf   r2.0<1;1,0>:hf    57.0:hf             
        add (32|M0)              r54.0<1>:hf   r2.0<1;1,0>:hf    58.0:hf             
        add (32|M0)              r53.0<1>:hf   r2.0<1;1,0>:hf    59.0:hf             
        add (32|M0)              r52.0<1>:hf   r2.0<1;1,0>:hf    60.0:hf             
        add (32|M0)              r51.0<1>:hf   r2.0<1;1,0>:hf    61.0:hf             
        add (32|M0)              r50.0<1>:hf   r2.0<1;1,0>:hf    62.0:hf             
        add (32|M0)              r49.0<1>:hf   r2.0<1;1,0>:hf    63.0:hf             
        add (32|M0)              r48.0<1>:hf   r2.0<1;1,0>:hf    64.0:hf             
        add (32|M0)              r47.0<1>:hf   r2.0<1;1,0>:hf    65.0:hf             
        add (32|M0)              r46.0<1>:hf   r2.0<1;1,0>:hf    66.0:hf             
        add (32|M0)              r45.0<1>:hf   r2.0<1;1,0>:hf    67.0:hf             
        add (32|M0)              r44.0<1>:hf   r2.0<1;1,0>:hf    68.0:hf             
        add (32|M0)              r43.0<1>:hf   r2.0<1;1,0>:hf    69.0:hf             
        add (32|M0)              r42.0<1>:hf   r2.0<1;1,0>:hf    70.0:hf             
        add (32|M0)              r41.0<1>:hf   r2.0<1;1,0>:hf    71.0:hf             
        add (32|M0)              r40.0<1>:hf   r2.0<1;1,0>:hf    72.0:hf             
        add (32|M0)              r39.0<1>:hf   r2.0<1;1,0>:hf    73.0:hf             
        add (32|M0)              r38.0<1>:hf   r2.0<1;1,0>:hf    74.0:hf             
        add (32|M0)              r37.0<1>:hf   r2.0<1;1,0>:hf    75.0:hf             
        add (32|M0)              r36.0<1>:hf   r2.0<1;1,0>:hf    76.0:hf             
        add (32|M0)              r35.0<1>:hf   r2.0<1;1,0>:hf    77.0:hf             
        add (32|M0)              r34.0<1>:hf   r2.0<1;1,0>:hf    78.0:hf             
        add (32|M0)              r33.0<1>:hf   r2.0<1;1,0>:hf    79.0:hf             
        add (32|M0)              r32.0<1>:hf   r2.0<1;1,0>:hf    80.0:hf             
        add (32|M0)              r31.0<1>:hf   r2.0<1;1,0>:hf    81.0:hf             
        add (32|M0)              r30.0<1>:hf   r2.0<1;1,0>:hf    82.0:hf             
        add (32|M0)              r29.0<1>:hf   r2.0<1;1,0>:hf    83.0:hf             
        add (32|M0)              r28.0<1>:hf   r2.0<1;1,0>:hf    84.0:hf             
        add (32|M0)              r27.0<1>:hf   r2.0<1;1,0>:hf    85.0:hf             
        add (32|M0)              r26.0<1>:hf   r2.0<1;1,0>:hf    86.0:hf             
        add (32|M0)              r25.0<1>:hf   r2.0<1;1,0>:hf    87.0:hf             
        add (32|M0)              r24.0<1>:hf   r2.0<1;1,0>:hf    88.0:hf             
        add (32|M0)              r23.0<1>:hf   r2.0<1;1,0>:hf    89.0:hf             
        add (32|M0)              r22.0<1>:hf   r2.0<1;1,0>:hf    90.0:hf             
        add (32|M0)              r21.0<1>:hf   r2.0<1;1,0>:hf    91.0:hf             
        add (32|M0)              r20.0<1>:hf   r2.0<1;1,0>:hf    92.0:hf             
        add (32|M0)              r19.0<1>:hf   r2.0<1;1,0>:hf    93.0:hf             
        add (32|M0)              r18.0<1>:hf   r2.0<1;1,0>:hf    94.0:hf             
        add (32|M0)              r17.0<1>:hf   r2.0<1;1,0>:hf    95.0:hf             
(W&f1.0) jmpi                                L3648                                
L2000:
        add (16|M0)              r8.0<1>:q     r14.0<1;1,0>:q    r3.0<0;1,0>:q    {Compacted}
        add (16|M16)             r10.0<1>:q    r12.0<1;1,0>:q    r3.0<0;1,0>:q    {Compacted}
        send.ugm (32|M0)         r12      r8  null:0  0x0            0x08200B80           {I@1,$3} // wr:4+0, rd:2; load.ugm.d16u32.a64
(W)     mov (1|M0)               r3.0<1>:d     0:w                              
        mov (32|M0)              r1.0<1>:uw    r12.0<2;1,0>:uw                  {$3.dst}
L2064:
(W)     add (1|M0)               r3.0<1>:d     r3.0<0;1,0>:d     1:w               {I@2}
        mad (32|M0)              r2.0<1>:hf    r3.4<0;0>:hf      r1.0<1;0>:hf      r2.0<1>:hf       {I@2}
        mad (32|M0)              r111.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r111.0<1>:hf    
        mad (32|M0)              r110.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r110.0<1>:hf    
        mad (32|M0)              r109.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r109.0<1>:hf    
        mad (32|M0)              r108.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r108.0<1>:hf    
        mad (32|M0)              r107.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r107.0<1>:hf    
        mad (32|M0)              r106.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r106.0<1>:hf    
        mad (32|M0)              r105.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r105.0<1>:hf    
        mad (32|M0)              r104.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r104.0<1>:hf    
        mad (32|M0)              r103.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r103.0<1>:hf    
        mad (32|M0)              r102.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r102.0<1>:hf    
        mad (32|M0)              r101.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r101.0<1>:hf    
        mad (32|M0)              r100.0<1>:hf  r3.4<0;0>:hf      r1.0<1;0>:hf      r100.0<1>:hf    
        mad (32|M0)              r99.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r99.0<1>:hf     
        mad (32|M0)              r98.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r98.0<1>:hf     
        mad (32|M0)              r97.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r97.0<1>:hf     
        mad (32|M0)              r96.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r96.0<1>:hf     
        mad (32|M0)              r95.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r95.0<1>:hf     
        mad (32|M0)              r94.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r94.0<1>:hf     
        mad (32|M0)              r93.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r93.0<1>:hf     
        mad (32|M0)              r92.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r92.0<1>:hf     
        mad (32|M0)              r91.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r91.0<1>:hf     
        mad (32|M0)              r90.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r90.0<1>:hf     
        mad (32|M0)              r89.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r89.0<1>:hf     
        mad (32|M0)              r88.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r88.0<1>:hf     
        mad (32|M0)              r87.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r87.0<1>:hf     
        mad (32|M0)              r86.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r86.0<1>:hf     
        mad (32|M0)              r85.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r85.0<1>:hf     
        mad (32|M0)              r84.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r84.0<1>:hf     
        mad (32|M0)              r83.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r83.0<1>:hf     
        mad (32|M0)              r82.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r82.0<1>:hf     
        mad (32|M0)              r81.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r81.0<1>:hf     
        mad (32|M0)              r80.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r80.0<1>:hf     
        mad (32|M0)              r79.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r79.0<1>:hf     
        mad (32|M0)              r78.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r78.0<1>:hf     
        mad (32|M0)              r77.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r77.0<1>:hf     
        mad (32|M0)              r76.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r76.0<1>:hf     
        mad (32|M0)              r75.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r75.0<1>:hf     
        mad (32|M0)              r74.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r74.0<1>:hf     
        mad (32|M0)              r73.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r73.0<1>:hf     
        mad (32|M0)              r72.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r72.0<1>:hf     
        mad (32|M0)              r71.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r71.0<1>:hf     
        mad (32|M0)              r70.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r70.0<1>:hf     
        mad (32|M0)              r69.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r69.0<1>:hf     
        mad (32|M0)              r68.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r68.0<1>:hf     
        mad (32|M0)              r67.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r67.0<1>:hf     
        mad (32|M0)              r66.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r66.0<1>:hf     
        mad (32|M0)              r65.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r65.0<1>:hf     
        mad (32|M0)              r64.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r64.0<1>:hf     
        mad (32|M0)              r63.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r63.0<1>:hf     
        mad (32|M0)              r62.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r62.0<1>:hf     
        mad (32|M0)              r61.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r61.0<1>:hf     
        mad (32|M0)              r60.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r60.0<1>:hf     
        mad (32|M0)              r59.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r59.0<1>:hf     
        mad (32|M0)              r58.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r58.0<1>:hf     
        mad (32|M0)              r57.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r57.0<1>:hf     
        mad (32|M0)              r56.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r56.0<1>:hf     
        mad (32|M0)              r55.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r55.0<1>:hf     
        mad (32|M0)              r54.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r54.0<1>:hf     
        mad (32|M0)              r53.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r53.0<1>:hf     
        mad (32|M0)              r52.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r52.0<1>:hf     
        mad (32|M0)              r51.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r51.0<1>:hf     
        mad (32|M0)              r50.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r50.0<1>:hf     
        mad (32|M0)              r49.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r49.0<1>:hf     
        mad (32|M0)              r48.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r48.0<1>:hf     
        mad (32|M0)              r47.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r47.0<1>:hf     
        mad (32|M0)              r46.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r46.0<1>:hf     
        mad (32|M0)              r45.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r45.0<1>:hf     
        mad (32|M0)              r44.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r44.0<1>:hf     
        mad (32|M0)              r43.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r43.0<1>:hf     
        mad (32|M0)              r42.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r42.0<1>:hf     
        mad (32|M0)              r41.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r41.0<1>:hf     
        mad (32|M0)              r40.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r40.0<1>:hf     
        mad (32|M0)              r39.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r39.0<1>:hf     
        mad (32|M0)              r38.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r38.0<1>:hf     
        mad (32|M0)              r37.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r37.0<1>:hf     
        mad (32|M0)              r36.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r36.0<1>:hf     
        mad (32|M0)              r35.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r35.0<1>:hf     
        mad (32|M0)              r34.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r34.0<1>:hf     
        mad (32|M0)              r33.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r33.0<1>:hf     
        mad (32|M0)              r32.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r32.0<1>:hf     
        mad (32|M0)              r31.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r31.0<1>:hf     
        mad (32|M0)              r30.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r30.0<1>:hf     
        mad (32|M0)              r29.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r29.0<1>:hf     
        mad (32|M0)              r28.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r28.0<1>:hf     
        mad (32|M0)              r27.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r27.0<1>:hf     
        mad (32|M0)              r26.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r26.0<1>:hf     
        mad (32|M0)              r25.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r25.0<1>:hf     
        mad (32|M0)              r24.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r24.0<1>:hf     
        mad (32|M0)              r23.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r23.0<1>:hf     
        mad (32|M0)              r22.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r22.0<1>:hf     
        mad (32|M0)              r21.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r21.0<1>:hf     
        mad (32|M0)              r20.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r20.0<1>:hf     
        mad (32|M0)              r19.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r19.0<1>:hf     
        mad (32|M0)              r18.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r18.0<1>:hf     
        mad (32|M0)              r17.0<1>:hf   r3.4<0;0>:hf      r1.0<1;0>:hf      r17.0<1>:hf     
(W)     cmp (32|M0)   (lt)f0.0   null<1>:ud    r3.0<0;1,0>:ud    r3.3<0;1,0>:ud   {I@1}
(W&f0.0) jmpi                                L2064                                
L3648:
        add (32|M0)              acc0.0<1>:hf  r2.0<1;1,0>:hf    r111.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r110.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r109.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r108.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r107.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r106.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r105.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r104.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r103.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r102.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r101.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r100.0<1;1,0>:hf
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r99.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r98.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r97.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r96.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r95.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r94.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r93.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r92.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r91.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r90.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r89.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r88.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r87.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r86.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r85.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r84.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r83.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r82.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r81.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r80.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r79.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r78.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r77.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r76.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r75.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r74.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r73.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r72.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r71.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r70.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r69.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r68.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r67.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r66.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r65.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r64.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r63.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r62.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r61.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r60.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r59.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r58.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r57.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r56.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r55.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r54.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r53.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r52.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r51.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r50.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r49.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r48.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r47.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r46.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r45.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r44.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r43.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r42.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r41.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r40.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r39.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r38.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r37.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r36.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r35.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r34.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r33.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r32.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r31.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r30.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r29.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r28.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r27.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r26.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r25.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r24.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r23.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r22.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r21.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r20.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r19.0<1;1,0>:hf 
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r18.0<1;1,0>:hf 
        add (32|M0)              r1.0<1>:hf    acc0.0<1;1,0>:hf  r17.0<1;1,0>:hf 
(W)     mov (16|M0)              r112.0<1>:ud  r16.0<1;1,0>:ud                 
        mov (32|M0)              r2.0<1>:ud    r1.0<1;1,0>:uw                   {F@1}
        send.ugm (32|M0)         null     r4  r2:2  0x0            0x08000B84           {I@1,$4} // wr:4+2, rd:0; store.ugm.d16u32.a64
(W)     send.gtwy (1|M0)         null     r112  null:0  0x0            0x02000010           {EOT,$5} // wr:1+0, rd:0; end of thread
L5232:
(W)     mov (16|M0)              null<1>:ud    0x8CEB6D98:ud                             
(W)     mov (16|M0)              null<1>:ud    0x7CBB6DF0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x8:ud                             
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
