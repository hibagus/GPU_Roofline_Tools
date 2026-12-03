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
(W)     macl (1|M0)              r3.0<1>:d     r2.3<0;1,0>:d     r4.1<0;1,0>:d    {Compacted,$1.dst}
(W)     mov (1|M0)               r47.1<1>:d     0:w                               {Compacted}
        add3 (32|M0)             r5.0<1>:d     r3.0<0;0>:d       r1.0<1;0>:uw      r2.0<0>:d        {@2,$0.dst}
        mov (16|M0)              r27.0<2>:ud   r5.0<1;1,0>:ud                   {Compacted,I@1}
        mov (16|M16)             r29.0<2>:ud   r6.0<1;1,0>:ud                   {Compacted}
        shl (16|M0)              r31.0<1>:q    r27.0<2;1,0>:ud   1:w               {I@2}
        shl (16|M16)             r33.0<1>:q    r29.0<2;1,0>:ud   1:w               {I@2}
        add (16|M0)              r7.0<1>:q     r31.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        add (16|M0)              r14.0<1>:q    r31.0<1;1,0>:q    r3.1<0;1,0>:q    {Compacted}
        add (16|M16)             r9.0<1>:q     r33.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@3}
        add (16|M16)             r16.0<1>:q    r33.0<1;1,0>:q    r3.1<0;1,0>:q    {Compacted}
        send.ugm (32|M0)         r12      r7  null:0  0x0            0x08200B80           {I@2,$2} // wr:4+0, rd:2; load.ugm.d16u32.a64
        send.ugm (32|M0)         r18      r14  null:0  0x0            0x08200B80           {I@1,$3} // wr:4+0, rd:2; load.ugm.d16u32.a64
        mov (32|M0)              r21.0<1>:uw   r12.0<2;1,0>:uw                  {$2.dst}
        mov (32|M0)              r22.0<1>:uw   r18.0<2;1,0>:uw                  {$3.dst}
        add (32|M0)              r11.0<1>:hf   r21.0<1;1,0>:hf   0.0:hf              {I@2}
        add (32|M0)              r24.0<1>:hf   r21.0<1;1,0>:hf   1.0:hf             
L432:
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     r11.0<1;0>:hf     r3.8<0>:hf       {A@1}
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     r24.0<1;0>:hf     r3.8<0>:hf       {F@2}
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
(W)     cmp (32|M0)   (lt)f0.0   null<1>:ud    r47.1<0;1,0>:ud    0x1FFFFFC:ud             
        mad (32|M0)              r11.0<1>:hf   r22.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r24.0<1>:hf   r22.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
(W&~f0.0) jmpi                               L624                                
L592:
(W)     add (1|M0)               r47.1<1>:d     r47.1<0;1,0>:d     4:w              
(W)     jmpi                                 L432                                
L624:
        add (32|M0)              r20.0<1>:hf   r11.0<1;1,0>:hf   r24.0<1;1,0>:hf  {F@1}
(W)     mov (16|M0)              r127.0<1>:f   r4.0<1;1,0>:f                   
        mov (32|M0)              r25.0<1>:ud   r20.0<1;1,0>:uw                  {F@2}
        send.ugm (32|M0)         null     r7  r25:2  0x0            0x08000B84           {I@1,$4} // wr:4+2, rd:0; store.ugm.d16u32.a64
(W)     send.gtwy (1|M0)         null     r127  null:0  0x0            0x02000010           {EOT,F@1,$5} // wr:1+0, rd:0; end of thread
L704:
(W)     mov (16|M0)              null<1>:ud    0x8BE1AAA7:ud                             
(W)     mov (16|M0)              null<1>:ud    0x19E2D9C2:ud                             
(W)     mov (16|M0)              null<1>:ud    0x0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x1B:ud                             
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
