side(S, T, R, I, I2) :- 
    pos(S, T, I, X, Y, A, B, C, _, _),
    pos(S, T, I2, X2, Y2, A2, B2, C2, _, _),
    I != I2,
    R = (A*X2) + (B*Y2) + C.

violation(S, T2, I) :- 
    side(S, T1, R1, I, I2), 
    side(S, T2, R2, I, I2), 
    R1 > 0, R2 > 0, 
    T2 = T1 + 1.

#show violation/3.