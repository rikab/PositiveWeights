C---user routine: accumulate per event, flush at N=0 so +/- pairs cancel
      SUBROUTINE SHPUSR(N,NA,ITYPE,P,WEIGHT)
      IMPLICIT NONE
      INCLUDE 'shapes.inc'
      INTEGER N,NA,ITYPE,I,J,K
      DOUBLE PRECISION P(4,7),WEIGHT,OBS(8),DOT,S,COSANG,PIJ

C---end of event: move the accumulators into the sums and their squares
      IF (N.EQ.0) THEN
        DO K=1,NO
          DO I=1,NB
            HS1(I,K)=HS1(I,K)+EV1(I,K)
            HQ1(I,K)=HQ1(I,K)+EV1(I,K)**2
            HS2(I,K)=HS2(I,K)+EV2(I,K)
            HQ2(I,K)=HQ2(I,K)+EV2(I,K)**2
            EV1(I,K)=0
            EV2(I,K)=0
          ENDDO
          DO I=1,NC
            CS1(I,K)=CS1(I,K)+CEV1(I,K)
            CQ1(I,K)=CQ1(I,K)+CEV1(I,K)**2
            CS2(I,K)=CS2(I,K)+CEV2(I,K)
            CQ2(I,K)=CQ2(I,K)+CEV2(I,K)**2
            CEV1(I,K)=0
            CEV2(I,K)=0
          ENDDO
        ENDDO
        S0SUM=S0SUM+S0ACC
        S0ACC=0
        RETURN
      ENDIF

C---born normalization from the order alpha^0 weights
      IF (NA.EQ.0) S0ACC=S0ACC+WEIGHT
      IF (N.LT.3.OR.NA.LT.1) RETURN

C---one fill per event shape
      CALL SHAPES(N,P,OBS)
      DO K=1,NO
        IF (OBS(K).GE.0D0) CALL SHPADD(K,OBS(K),WEIGHT,NA)
      ENDDO

C---energy-energy correlation: one fill per pair at weight 2 E_i E_j / s
      S=DOT(P,5,5)
      DO J=2,N
        DO I=1,J-1
          PIJ=SQRT((P(1,I)**2+P(2,I)**2+P(3,I)**2)
     $         *(P(1,J)**2+P(2,J)**2+P(3,J)**2))
          COSANG=(P(1,I)*P(1,J)+P(2,I)*P(2,J)+P(3,I)*P(3,J))/PIJ
          CALL SHPADD(6,COSANG,WEIGHT*2*DOT(P,I,5)*DOT(P,J,5)/S**2,NA)
        ENDDO
      ENDDO
      END
C-----------------------------------------------------------------------
C---add one weight to the differential bin and to every tail above a cut
      SUBROUTINE SHPADD(K,X,WT,NA)
      IMPLICIT NONE
      INCLUDE 'shapes.inc'
      INTEGER K,NA,IB,I
      DOUBLE PRECISION X,WT,W
      W=(XHI(K)-XLO(K))/NB
      IB=INT((X-XLO(K))/W)+1
      IF (IB.GE.1.AND.IB.LE.NB) THEN
        IF (NA.EQ.1) EV1(IB,K)=EV1(IB,K)+WT/W
        IF (NA.EQ.2) EV2(IB,K)=EV2(IB,K)+WT/W
      ENDIF

C---EEC has no tail table
      IF (K.EQ.6) RETURN
      DO I=1,NC
        IF (X.GT.CUT(I)) THEN
          IF (NA.EQ.1) CEV1(I,K)=CEV1(I,K)+WT
          IF (NA.EQ.2) CEV2(I,K)=CEV2(I,K)+WT
        ENDIF
      ENDDO
      END
