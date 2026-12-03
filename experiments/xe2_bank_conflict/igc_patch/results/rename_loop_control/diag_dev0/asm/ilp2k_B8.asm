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
(W)     mov (16|M0)              r4.0<1>:ud    r0.0<1;1,0>:ud                  
(W)     or (1|M0)                cr0.0<1>:ud   cr0.0<0;1,0>:ud   0x400004C0:ud              {A@1}
(W)     mul (1|M0)               acc0.0<1>:d   r2.3<0;1,0>:d     r4.2<0;1,0>:uw   {A@1}
(W)     macl (1|M0)              r5.0<1>:d     r2.3<0;1,0>:d     r4.1<0;1,0>:d   
(W)     cmp (32|M0)   (eq)f0.0   null<1>:d     r3.3<0;1,0>:d     0:w               {$1.dst}
        add3 (32|M0)             r6.0<1>:d     r5.0<0;0>:d       r1.0<1;0>:uw      r2.0<0>:d        {@2,$0.dst}
        mov (16|M0)              r26.0<2>:ud   r6.0<1;1,0>:ud                   {Compacted,I@1}
        mov (16|M16)             r28.0<2>:ud   r7.0<1;1,0>:ud                   {Compacted}
        shl (16|M0)              r30.0<1>:q    r26.0<2;1,0>:ud   1:w               {I@2}
        shl (16|M16)             r32.0<1>:q    r28.0<2;1,0>:ud   1:w               {I@2}
        add (16|M0)              r8.0<1>:q     r30.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        add (16|M16)             r10.0<1>:q    r32.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        send.ugm (32|M0)         r14      r8  null:0  0x0            0x08200B80           {I@1,$2} // wr:4+0, rd:2; load.ugm.d16u32.a64
        mov (32|M0)              r12.0<1>:uw   r14.0<2;1,0>:uw                  {$2.dst}
        add (32|M0)              r13.0<1>:hf   r12.0<1;1,0>:hf   1.0:hf              {I@1}
(W&f0.0) jmpi                                L832                                
L400:
        add (16|M0)              r16.0<1>:q    r30.0<1;1,0>:q    r3.0<0;1,0>:q    {Compacted}
        add (16|M16)             r18.0<1>:q    r32.0<1;1,0>:q    r3.0<0;1,0>:q    {Compacted}
        send.ugm (32|M0)         r20      r16  null:0  0x0            0x08200B80           {I@1,$3} // wr:4+0, rd:2; load.ugm.d16u32.a64
(W)     cmp (32|M0)   (lt)f3.0   null<1>:ud    r3.3<0;1,0>:ud    0x4:uw             
(W)     and (1|M0)               r2.8<1>:d     r3.3<0;1,0>:d     3:w              
        mov (32|M0)              r22.0<1>:uw   r20.0<2;1,0>:uw                  {$3.dst}
(W&f3.0) jmpi                                L736                                
L496:
(W)     and (1|M0)               r2.9<1>:d     r3.3<0;1,0>:d     -4:w              
(W)     mov (1|M0)               r2.10<1>:d    0:w                              
L528:
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     r12.0<1;0>:hf     r3.4<0>:hf       {I@4}
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     r13.0<1;0>:hf     r3.4<0>:hf       {F@2}
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.4<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.4<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.4<0>:hf      
(W)     add (1|M0)               r2.10<1>:d    r2.10<0;1,0>:d    4:w               {I@1}
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.4<0>:hf      
(W)     cmp (32|M0)   (eq)f2.0   null<1>:d     r2.10<0;1,0>:d    r2.9<0;1,0>:d    {I@1}
        mad (32|M0)              r12.0<1>:hf   r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.4<0>:hf      
        mad (32|M0)              r13.0<1>:hf   r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.4<0>:hf      
(W&~f2.0) jmpi                               L528                                
L704:
(W)     cmp (32|M0)   (eq)f1.0   null<1>:d     r2.8<0;1,0>:d     0:w              
(W&f1.0) jmpi                                L832                                
L736:
(W)     mov (1|M0)               r2.11<1>:d    0:w                              
L752:
(W)     add (1|M0)               r2.11<1>:d    r2.11<0;1,0>:d    1:w               {I@1}
        mad (32|M0)              r12.0<1>:hf   r22.0<1;0>:hf     r12.0<1;0>:hf     r3.4<0>:hf       {F@2}
        mad (32|M0)              r13.0<1>:hf   r22.0<1;0>:hf     r13.0<1;0>:hf     r3.4<0>:hf       {F@2}
(W)     cmp (32|M0)   (eq)f0.0   null<1>:d     r2.11<0;1,0>:d    r2.8<0;1,0>:d    {I@1}
(W&~f0.0) jmpi                               L752                                
L832:
        add (32|M0)              r23.0<1>:hf   r12.0<1;1,0>:hf   r13.0<1;1,0>:hf  {F@1}
(W)     mov (16|M0)              r127.0<1>:f   r4.0<1;1,0>:f                   
        mov (32|M0)              r24.0<1>:ud   r23.0<1;1,0>:uw                  {F@2}
        send.ugm (32|M0)         null     r8  r24:2  0x0            0x08000B84           {I@1,$4} // wr:4+2, rd:0; store.ugm.d16u32.a64
(W)     send.gtwy (1|M0)         null     r127  null:0  0x0            0x02000010           {EOT,F@1,$5} // wr:1+0, rd:0; end of thread
L912:
(W)     mov (16|M0)              null<1>:ud    0x8B11FD9A:ud                             
(W)     mov (16|M0)              null<1>:ud    0x728D0578:ud                             
(W)     mov (16|M0)              null<1>:ud    0x0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x1:ud                             
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
