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
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r4.2<0;1,0>:uw   {A@1}
(W)     macl (1|M0)              r6.0<1>:ud    r2.3<0;1,0>:ud    r4.1<0;1,0>:ud  
(W)     mul (1|M0)               acc0.0<1>:ud  r2.3<0;1,0>:ud    r4.2<0;1,0>:uw  
(W)     mach (1|M0)              r5.0<1>:d     r2.3<0;1,0>:ud    r4.1<0;1,0>:ud  
        mov (16|M0)              r51.0<4>:uw   r1.0<1;1,0>:uw                   {$0.dst}
        mov (16|M16)             r65.0<4>:uw   r1.16<1;1,0>:uw                 
(W)     mov (1|M0)               r6.1<1>:d     r5.0<0;1,0>:d                    {I@3}
(W)     cmp (32|M0)   (eq)f0.0   null<1>:d     r3.6<0;1,0>:d     0:w               {$1.dst}
        add (16|M0)              r67.0<1>:q    r6.0<0;1,0>:q     r51.0<4;1,0>:uw  {I@2}
        add (16|M16)             r81.0<1>:q    r6.0<0;1,0>:q     r65.0<4;1,0>:uw 
        add (16|M0)              r83.0<1>:q    r67.0<1;1,0>:q    r2.0<0;1,0>:ud   {I@2}
        add (16|M16)             r97.0<1>:q    r81.0<1;1,0>:q    r2.0<0;1,0>:ud   {I@2}
        shl (16|M0)              r99.0<1>:q    r83.0<1;1,0>:q    1:w               {Compacted,I@2}
        shl (16|M16)             r113.0<1>:q   r97.0<1;1,0>:q    1:w               {Compacted,I@2}
        add (16|M0)              r7.0<1>:q     r99.0<1;1,0>:q    r2.3<0;1,0>:q    {Compacted,I@2}
        add (16|M16)             r9.0<1>:q     r113.0<1;1,0>:q   r2.3<0;1,0>:q    {Compacted,I@2}
        send.ugm (32|M0)         r12      r7  null:0  0x0            0x08200B80           {I@1,$2} // wr:4+0, rd:2; load.ugm.d16u32.a64
        mov (32|M0)              r11.0<1>:uw   r12.0<2;1,0>:uw                  {$2.dst}
        add (32|M0)              r14.0<1>:hf   r11.0<1;1,0>:hf   1.0:hf              {I@1}
        add (32|M0)              r15.0<1>:hf   r11.0<1;1,0>:hf   2.0:hf             
        add (32|M0)              r16.0<1>:hf   r11.0<1;1,0>:hf   3.0:hf             
        add (32|M0)              r22.0<1>:hf   r11.0<1;1,0>:hf   4.0:hf             
        add (32|M0)              r23.0<1>:hf   r11.0<1;1,0>:hf   5.0:hf             
        add (32|M0)              r24.0<1>:hf   r11.0<1;1,0>:hf   6.0:hf             
        add (32|M0)              r25.0<1>:hf   r11.0<1;1,0>:hf   7.0:hf             
(W&f0.0) jmpi                                L3424                                
L592:
        add (16|M0)              r17.0<1>:q    r99.0<1;1,0>:q    r3.0<0;1,0>:q    {Compacted}
        add (16|M16)             r19.0<1>:q    r113.0<1;1,0>:q   r3.0<0;1,0>:q    {Compacted}
        send.ugm (32|M0)         r26      r17  null:0  0x0            0x08200B80           {I@1,$3} // wr:4+0, rd:2; load.ugm.d16u32.a64
(W)     cmp (32|M0)   (lt)f3.0   null<1>:ud    r3.6<0;1,0>:ud    0x4:uw             
(W)     and (1|M0)               r2.8<1>:d     r3.6<0;1,0>:d     3:w              
        mov (32|M0)              r34.0<1>:uw   r26.0<2;1,0>:uw                  {$3.dst}
(W&f3.0) jmpi                                L2848                                
L688:
(W)     and (1|M0)               r2.9<1>:d     r3.6<0;1,0>:d     -4:w              
(W)     mov (1|M0)               r2.10<1>:d    0:w                              
L720:
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     r11.0<1;0>:hf     r3.8<0>:hf       {I@4}
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     r14.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     r15.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     r16.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r28.0<1>:hf   r34.0<1;0>:hf     r22.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r29.0<1>:hf   r34.0<1;0>:hf     r23.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r30.0<1>:hf   r34.0<1;0>:hf     r24.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r31.0<1>:hf   r34.0<1;0>:hf     r25.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r32.0<1>:hf   r34.0<1;0>:hf     r28.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r38.0<1>:hf   r34.0<1;0>:hf     r29.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r39.0<1>:hf   r34.0<1;0>:hf     r30.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r40.0<1>:hf   r34.0<1;0>:hf     r31.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r41.0<1>:hf   r34.0<1;0>:hf     r32.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r42.0<1>:hf   r34.0<1;0>:hf     r38.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r43.0<1>:hf   r34.0<1;0>:hf     r39.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r44.0<1>:hf   r34.0<1;0>:hf     r40.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r45.0<1>:hf   r34.0<1;0>:hf     r41.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r46.0<1>:hf   r34.0<1;0>:hf     r42.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r47.0<1>:hf   r34.0<1;0>:hf     r43.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r48.0<1>:hf   r34.0<1;0>:hf     r44.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r54.0<1>:hf   r34.0<1;0>:hf     r45.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r55.0<1>:hf   r34.0<1;0>:hf     r46.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r56.0<1>:hf   r34.0<1;0>:hf     r47.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r57.0<1>:hf   r34.0<1;0>:hf     r48.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r58.0<1>:hf   r34.0<1;0>:hf     r54.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r59.0<1>:hf   r34.0<1;0>:hf     r55.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r60.0<1>:hf   r34.0<1;0>:hf     r56.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r61.0<1>:hf   r34.0<1;0>:hf     r57.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r62.0<1>:hf   r34.0<1;0>:hf     r58.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r63.0<1>:hf   r34.0<1;0>:hf     r59.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r64.0<1>:hf   r34.0<1;0>:hf     r60.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r70.0<1>:hf   r34.0<1;0>:hf     r61.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r71.0<1>:hf   r34.0<1;0>:hf     r62.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r72.0<1>:hf   r34.0<1;0>:hf     r63.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r73.0<1>:hf   r34.0<1;0>:hf     r64.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r74.0<1>:hf   r34.0<1;0>:hf     r70.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r75.0<1>:hf   r34.0<1;0>:hf     r71.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r76.0<1>:hf   r34.0<1;0>:hf     r72.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r77.0<1>:hf   r34.0<1;0>:hf     r73.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r78.0<1>:hf   r34.0<1;0>:hf     r74.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r79.0<1>:hf   r34.0<1;0>:hf     r75.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r80.0<1>:hf   r34.0<1;0>:hf     r76.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r86.0<1>:hf   r34.0<1;0>:hf     r77.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r87.0<1>:hf   r34.0<1;0>:hf     r78.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r88.0<1>:hf   r34.0<1;0>:hf     r79.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r89.0<1>:hf   r34.0<1;0>:hf     r80.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r90.0<1>:hf   r34.0<1;0>:hf     r86.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r91.0<1>:hf   r34.0<1;0>:hf     r87.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r92.0<1>:hf   r34.0<1;0>:hf     r88.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r93.0<1>:hf   r34.0<1;0>:hf     r89.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r94.0<1>:hf   r34.0<1;0>:hf     r90.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r95.0<1>:hf   r34.0<1;0>:hf     r91.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r96.0<1>:hf   r34.0<1;0>:hf     r92.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r102.0<1>:hf  r34.0<1;0>:hf     r93.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r103.0<1>:hf  r34.0<1;0>:hf     r94.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r104.0<1>:hf  r34.0<1;0>:hf     r95.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r105.0<1>:hf  r34.0<1;0>:hf     r96.0<1;0>:hf     r3.8<0>:hf       {F@5}
        mad (32|M0)              r106.0<1>:hf  r34.0<1;0>:hf     r102.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r107.0<1>:hf  r34.0<1;0>:hf     r103.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r108.0<1>:hf  r34.0<1;0>:hf     r104.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
(W)     add (1|M0)               r2.10<1>:d    r2.10<0;1,0>:d    4:w               {I@1}
        mad (32|M0)              r110.0<1>:hf  r34.0<1;0>:hf     r105.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r112.0<1>:hf  r34.0<1;0>:hf     r106.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r118.0<1>:hf  r34.0<1;0>:hf     r107.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r120.0<1>:hf  r34.0<1;0>:hf     r108.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r11.0<1>:hf   r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
(W)     cmp (32|M0)   (eq)f2.0   null<1>:d     r2.10<0;1,0>:d    r2.9<0;1,0>:d    {I@1}
        mad (32|M0)              r14.0<1>:hf   r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r15.0<1>:hf   r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r16.0<1>:hf   r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r22.0<1>:hf   r34.0<1;0>:hf     r110.0<1;0>:hf    r3.8<0>:hf       {F@7}
        mad (32|M0)              r23.0<1>:hf   r34.0<1;0>:hf     r112.0<1;0>:hf    r3.8<0>:hf       {F@7}
        mad (32|M0)              r24.0<1>:hf   r34.0<1;0>:hf     r118.0<1;0>:hf    r3.8<0>:hf       {F@7}
        mad (32|M0)              r25.0<1>:hf   r34.0<1;0>:hf     r120.0<1;0>:hf    r3.8<0>:hf       {F@7}
(W&~f2.0) jmpi                               L720                                
L2816:
(W)     cmp (32|M0)   (eq)f1.0   null<1>:d     r2.8<0;1,0>:d     0:w              
(W&f1.0) jmpi                                L3424                                
L2848:
(W)     mov (1|M0)               r2.11<1>:d    0:w                              
L2864:
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     r11.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     r14.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     r15.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     r16.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc0.0<1>:hf  r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              acc1.0<1>:hf  r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r109.0<1>:hf  r34.0<1;0>:hf     r22.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r111.0<1>:hf  r34.0<1;0>:hf     r23.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r119.0<1>:hf  r34.0<1;0>:hf     r24.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              r121.0<1>:hf  r34.0<1;0>:hf     r25.0<1;0>:hf     r3.8<0>:hf      
        mad (32|M0)              acc2.0<1>:hf  r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r122.0<1>:hf  r34.0<1;0>:hf     r109.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r123.0<1>:hf  r34.0<1;0>:hf     r111.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r124.0<1>:hf  r34.0<1;0>:hf     r119.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r125.0<1>:hf  r34.0<1;0>:hf     r121.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              acc3.0<1>:hf  r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
(W)     add (1|M0)               r2.11<1>:d    r2.11<0;1,0>:d    1:w               {I@1}
        mad (32|M0)              r126.0<1>:hf  r34.0<1;0>:hf     r122.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r21.0<1>:hf   r34.0<1;0>:hf     r123.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r33.0<1>:hf   r34.0<1;0>:hf     r124.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r35.0<1>:hf   r34.0<1;0>:hf     r125.0<1;0>:hf    r3.8<0>:hf       {F@5}
        mad (32|M0)              r11.0<1>:hf   r34.0<1;0>:hf     acc0.0<1;0>:hf    r3.8<0>:hf      
(W)     cmp (32|M0)   (eq)f0.0   null<1>:d     r2.11<0;1,0>:d    r2.8<0;1,0>:d    {I@1}
        mad (32|M0)              r14.0<1>:hf   r34.0<1;0>:hf     acc1.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r15.0<1>:hf   r34.0<1;0>:hf     acc2.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r16.0<1>:hf   r34.0<1;0>:hf     acc3.0<1;0>:hf    r3.8<0>:hf      
        mad (32|M0)              r22.0<1>:hf   r34.0<1;0>:hf     r126.0<1;0>:hf    r3.8<0>:hf       {F@7}
        mad (32|M0)              r23.0<1>:hf   r34.0<1;0>:hf     r21.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              r24.0<1>:hf   r34.0<1;0>:hf     r33.0<1;0>:hf     r3.8<0>:hf       {F@7}
        mad (32|M0)              r25.0<1>:hf   r34.0<1;0>:hf     r35.0<1;0>:hf     r3.8<0>:hf       {F@7}
(W&~f0.0) jmpi                               L2864                                
L3424:
        add (32|M0)              acc0.0<1>:hf  r11.0<1;1,0>:hf   r14.0<1;1,0>:hf  {F@7}
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r15.0<1;1,0>:hf  {F@7}
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r16.0<1;1,0>:hf  {F@7}
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r22.0<1;1,0>:hf  {F@7}
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r23.0<1;1,0>:hf  {F@7}
        add (32|M0)              acc0.0<1>:hf  acc0.0<1;1,0>:hf  r24.0<1;1,0>:hf  {F@7}
        add (32|M0)              r36.0<1>:hf   acc0.0<1;1,0>:hf  r25.0<1;1,0>:hf  {F@7}
(W)     mov (16|M0)              r127.0<1>:ud  r4.0<1;1,0>:ud                  
        mov (32|M0)              r49.0<1>:ud   r36.0<1;1,0>:uw                  {F@1}
        send.ugm (32|M0)         null     r7  r49:2  0x0            0x08000B84           {I@1,$4} // wr:4+2, rd:0; store.ugm.d16u32.a64
(W)     send.gtwy (1|M0)         null     r127  null:0  0x0            0x02000010           {EOT,$5} // wr:1+0, rd:0; end of thread
L3600:
(W)     mov (16|M0)              null<1>:ud    0xEDB2B504:ud                             
(W)     mov (16|M0)              null<1>:ud    0x8F9C7E6F:ud                             
(W)     mov (16|M0)              null<1>:ud    0x0:ud                             
(W)     mov (16|M0)              null<1>:ud    0x11:ud                             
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
