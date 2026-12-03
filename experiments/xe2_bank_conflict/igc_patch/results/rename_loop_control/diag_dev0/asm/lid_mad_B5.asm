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
        mov (32|M0)              r16.0<2>:uw   r1.0<1;1,0>:uw                   {A@1,$0.dst}
(W)     cmp (32|M0)   (eq)f1.0   null<1>:d     r3.1<0;1,0>:d     0:w               {$1.dst}
        mov (32|M0)              r7.0<1>:f     r16.0<2;1,0>:uw                  {I@2}
(W&f1.0) jmpi                                L384                                
L272:
        mov (32|M0)              r10.0<1>:f    0.0:f                               {Compacted}
(W)     mov (1|M0)               r2.8<1>:d     0:w                              
L296:
(W)     add (1|M0)               r2.8<1>:d     r2.8<0;1,0>:d     1:w               {I@1}
        mad (32|M0)              r10.0<1>:f    r10.0<1;0>:f      r7.0<1;0>:f       r3.0<0>:f        {Compacted,F@1}
(W)     cmp (32|M0)   (lt)f0.0   null<1>:ud    r2.8<0;1,0>:ud    r3.1<0;1,0>:ud   {I@1}
        mad (32|M0)              r7.0<1>:f     r3.0<0;0>:f       r10.0<1;0>:f      r7.0<1>:f        {F@1}
(W&f0.0) jmpi                                L296                                
L368:
        add (32|M0)              r7.0<1>:f     r10.0<1;1,0>:f    r7.0<1;1,0>:f    {F@1}
L384:
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r4.2<0;1,0>:uw  
(W)     macl (1|M0)              r6.0<1>:ud    r2.3<0;1,0>:ud    r4.1<0;1,0>:ud  
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r4.2<0;1,0>:uw  
(W)     mach (1|M0)              r5.0<1>:d     r2.3<0;1,0>:ud    r4.1<0;1,0>:ud  
        mov (16|M0)              r18.0<4>:uw   r1.0<1;1,0>:uw                  
        mov (16|M16)             r20.0<4>:uw   r1.16<1;1,0>:uw                 
(W)     mov (1|M0)               r6.1<1>:d     r5.0<0;1,0>:d                    {Compacted,I@3}
(W)     mov (16|M0)              r127.0<1>:ud  r4.0<1;1,0>:ud                   {Compacted}
        add (16|M0)              r22.0<1>:q    r6.0<0;1,0>:q     r18.0<4;1,0>:uw  {I@2}
        add (16|M16)             r24.0<1>:q    r6.0<0;1,0>:q     r20.0<4;1,0>:uw 
        add (16|M0)              r26.0<1>:q    r22.0<1;1,0>:q    r2.0<0;1,0>:ud   {I@2}
        add (16|M16)             r28.0<1>:q    r24.0<1;1,0>:q    r2.0<0;1,0>:ud   {I@2}
        shl (16|M0)              r30.0<1>:q    r26.0<1;1,0>:q    2:w               {Compacted,I@2}
        shl (16|M16)             r32.0<1>:q    r28.0<1;1,0>:q    2:w               {Compacted,I@2}
        add (16|M0)              r12.0<1>:q    r30.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        add (16|M16)             r14.0<1>:q    r32.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        send.ugm (32|M0)         null     r12  r7:2  0x0            0x08000584           {A@1,$2} // wr:4+2, rd:0; store.ugm.d32.a64
(W)     send.gtwy (1|M0)         null     r127  null:0  0x0            0x02000010           {EOT,$3} // wr:1+0, rd:0; end of thread
L624:
(W)     mov (16|M0)              null<1>:ud    0xDFDD2994:ud                             
(W)     mov (16|M0)              null<1>:ud    0x3E0CCFE7:ud                             
(W)     mov (16|M0)              null<1>:ud    0x0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x7:ud                             
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
        illegal                
