C---event shapes of a 3 or 4 parton event: tau, C, rho_H, B_T, B_W, -, y3, y4
      SUBROUTINE SHAPES(N,P,OBS)
      IMPLICIT NONE
      INTEGER N,I,J,M,MASK,BEST
      DOUBLE PRECISION P(4,7),OBS(8),DOT,S,PSUM,PMOD(7),PS(3),PN,PNB,
     $     AXIS(3),PH(4,2),HB(2),HM(2),PROJ
      S=DOT(P,5,5)

C---momentum magnitudes and their sum
      PSUM=0
      DO I=1,N
        PMOD(I)=SQRT(P(1,I)**2+P(2,I)**2+P(3,I)**2)
        PSUM=PSUM+PMOD(I)
      ENDDO

C---thrust: the largest momentum sum over every subset of partons
      PNB=-1
      BEST=0
      DO MASK=1,2**N-2
        DO J=1,3
          PS(J)=0
        ENDDO
        DO I=1,N
          IF (BTEST(MASK,I-1)) THEN
            DO J=1,3
              PS(J)=PS(J)+P(J,I)
            ENDDO
          ENDIF
        ENDDO
        PN=SQRT(PS(1)**2+PS(2)**2+PS(3)**2)
        IF (PN.GT.PNB) THEN
          PNB=PN
          BEST=MASK
          DO J=1,3
            AXIS(J)=PS(J)/PN
          ENDDO
        ENDIF
      ENDDO
      OBS(1)=1-2*PNB/PSUM

C---hemisphere four-momenta and broadenings about the thrust axis
      DO M=1,2
        HB(M)=0
        DO J=1,4
          PH(J,M)=0
        ENDDO
      ENDDO
      DO I=1,N
        M=2
        IF (BTEST(BEST,I-1)) M=1
        DO J=1,4
          PH(J,M)=PH(J,M)+P(J,I)
        ENDDO
        PROJ=P(1,I)*AXIS(1)+P(2,I)*AXIS(2)+P(3,I)*AXIS(3)
        HB(M)=HB(M)+SQRT(MAX(PMOD(I)**2-PROJ**2,0D0))
      ENDDO
      DO M=1,2
        HM(M)=MAX(PH(4,M)**2-PH(1,M)**2-PH(2,M)**2-PH(3,M)**2,0D0)
      ENDDO
      OBS(3)=MAX(HM(1),HM(2))/S
      OBS(4)=(HB(1)+HB(2))/(2*PSUM)
      OBS(5)=MAX(HB(1),HB(2))/(2*PSUM)

C---C-parameter, 3 sum_{i<j} E_i E_j sin^2 theta_ij / s
      OBS(2)=3
      DO J=2,N
        DO I=1,J-1
          OBS(2)=OBS(2)-3*DOT(P,I,J)**2/(DOT(P,I,5)*DOT(P,J,5))
        ENDDO
      ENDDO

C---EEC is filled per pair by the user routine
      OBS(6)=-1
      CALL JADEY(N,P,S,OBS(7),OBS(8))
      END
C-----------------------------------------------------------------------
C---JADE y3 and y4 with y = 2 p_i.p_j / s and E-scheme merging
      SUBROUTINE JADEY(N,P,S,Y3,Y4)
      IMPLICIT NONE
      INTEGER N,I,J,K,L,M
      DOUBLE PRECISION P(4,7),S,Y3,Y4,Y,DOT,QJ(4,3)

C---closest pair of a 4 parton event, no 4-jet value for 3 partons
      Y4=-1
      K=0
      L=0
      IF (N.EQ.4) THEN
        Y4=1D30
        DO J=2,N
          DO I=1,J-1
            Y=2*DOT(P,I,J)/S
            IF (Y.LT.Y4) THEN
              Y4=Y
              K=I
              L=J
            ENDIF
          ENDDO
        ENDDO
      ENDIF

C---three jets: the unmerged partons, then the merged pair
      M=0
      DO I=1,N
        IF (I.NE.K.AND.I.NE.L) THEN
          M=M+1
          DO J=1,4
            QJ(J,M)=P(J,I)
          ENDDO
        ENDIF
      ENDDO
      IF (N.EQ.4) THEN
        DO J=1,4
          QJ(J,3)=P(J,K)+P(J,L)
        ENDDO
      ENDIF

C---y3: the smallest 2 q_a.q_b / s among the three jets
      Y3=1D30
      DO J=2,3
        DO I=1,J-1
          Y=2*(QJ(4,I)*QJ(4,J)-QJ(1,I)*QJ(1,J)-QJ(2,I)*QJ(2,J)
     $         -QJ(3,I)*QJ(3,J))/S
          IF (Y.LT.Y3) Y3=Y
        ENDDO
      ENDDO
      END
