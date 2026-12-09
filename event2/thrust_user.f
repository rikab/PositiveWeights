C---driver: reads NEV, two RANGEN seeds, output filename from stdin
      PROGRAM E2THRUST
      IMPLICIT NONE
      INTEGER NEV,NF,IS1,IS2
      DOUBLE PRECISION EM,R(2)
      CHARACTER*80 FNAME
      EXTERNAL THRUSR
      READ *,NEV,IS1,IS2
      READ '(A)',FNAME
      R(1)=IS1
      R(2)=IS2
      CALL RANGEN(0,R)
      NF=5
      EM=91.19D0
      CALL THRIN(FNAME)
      CALL EVENT2(NEV,EM,NF,THRUSR)
      CALL THROUT(NEV)
      END
C-----------------------------------------------------------------------
C---log-spaced d/Q cut values for the SEMD ball
      SUBROUTINE SEMCUT(DCUT)
      IMPLICIT NONE
      INTEGER NC,I
      PARAMETER (NC=49)
      DOUBLE PRECISION DCUT(NC),DCLO,DCHI
      PARAMETER (DCLO=-2.5D0,DCHI=-0.39794000867D0)
      DO I=1,NC
        DCUT(I)=10D0**(DCLO+(DCHI-DCLO)*(I-1)/(NC-1))
      ENDDO
      END
C-----------------------------------------------------------------------
C---SEMD from an n-parton event to the back-to-back pair, in units of Q
      SUBROUTINE SEMD2P(N,P,XE,DIST)
      IMPLICIT NONE
      INTEGER N,I,J,K,M,NP
      DOUBLE PRECISION P(4,7),XE(7),DIST,POS(21),WGT(21),PT,WT,
     $     C,S2,ORIG,CUM,LOW,CROSS,SELF,PMOD(7)
      NP=0
      ORIG=0

C---peak positions sin(theta_ij/2) with weights 2 x_i x_j
      DO I=1,N
        ORIG=ORIG+XE(I)**2
        PMOD(I)=P(4,I)
      ENDDO
      DO J=2,N
        DO I=1,J-1
          C=(P(1,I)*P(1,J)+P(2,I)*P(2,J)+P(3,I)*P(3,J))
     $        /MAX(PMOD(I)*PMOD(J),1D-300)
          IF (C.GT.1D0) C=1D0
          IF (C.LT.-1D0) C=-1D0
          NP=NP+1
          POS(NP)=SQRT(0.5D0*(1D0-C))
          WGT(NP)=2D0*XE(I)*XE(J)
        ENDDO
      ENDDO

C---insertion sort by position
      DO I=2,NP
        PT=POS(I)
        WT=WGT(I)
        K=I-1
        DO WHILE (K.GE.1.AND.POS(MAX(K,1)).GT.PT)
          POS(K+1)=POS(K)
          WGT(K+1)=WGT(K)
          K=K-1
        ENDDO
        POS(K+1)=PT
        WGT(K+1)=WT
      ENDDO

C---one-dimensional optimal transport against a single peak at omega = 1
      CROSS=0
      SELF=0
      CUM=ORIG
      DO I=1,NP
        LOW=CUM
        CUM=CUM+WGT(I)
        SELF=SELF+WGT(I)*POS(I)**2
        S2=MIN(CUM,1D0)-MAX(LOW,0.5D0)
        IF (S2.GT.0D0) CROSS=CROSS+POS(I)*S2
      ENDDO
      DIST=SELF+0.5D0-2D0*CROSS
      IF (DIST.LT.0D0) DIST=0D0
      DIST=SQRT(DIST)
      END
C-----------------------------------------------------------------------
C---zero the SEMD ball accumulators
      SUBROUTINE THRIN(FNAME)
      IMPLICIT NONE
      CHARACTER*80 FNAME
      INTEGER NC,I
      PARAMETER (NC=49)
      DOUBLE PRECISION DS1(NC),DQ1(NC),DS2(NC),DQ2(NC),
     $     DEV1(NC),DEV2(NC),S0SUM,S0ACC
      COMMON /SEMTAI/ DS1,DQ1,DS2,DQ2,DEV1,DEV2,S0SUM,S0ACC
      CHARACTER*80 FOUT
      COMMON /THRFIL/ FOUT
      FOUT=FNAME
      S0SUM=0
      S0ACC=0
      DO I=1,NC
        DS1(I)=0
        DQ1(I)=0
        DS2(I)=0
        DQ2(I)=0
        DEV1(I)=0
        DEV2(I)=0
      ENDDO
      END
C-----------------------------------------------------------------------
C---user routine: accumulate per event, flush at N=0 so +/- pairs cancel
      SUBROUTINE THRUSR(N,NA,ITYPE,P,WEIGHT)
      IMPLICIT NONE
      INTEGER N,NA,ITYPE,I,NC
      PARAMETER (NC=49)
      DOUBLE PRECISION P(4,7),WEIGHT,DOT,OS,ORS,E(7),DCUT(NC),XE(7),
     $     DSEMD
      DOUBLE PRECISION DS1(NC),DQ1(NC),DS2(NC),DQ2(NC),
     $     DEV1(NC),DEV2(NC),S0SUM,S0ACC
      COMMON /SEMTAI/ DS1,DQ1,DS2,DQ2,DEV1,DEV2,S0SUM,S0ACC
C---end of event: move the accumulators into the sums and their squares
      IF (N.EQ.0) THEN
        DO I=1,NC
          DS1(I)=DS1(I)+DEV1(I)
          DQ1(I)=DQ1(I)+DEV1(I)**2
          DS2(I)=DS2(I)+DEV2(I)
          DQ2(I)=DQ2(I)+DEV2(I)**2
          DEV1(I)=0
          DEV2(I)=0
        ENDDO
        S0SUM=S0SUM+S0ACC
        S0ACC=0
        RETURN
      ENDIF
C---born normalization from the order alpha^0 weights
      IF (NA.EQ.0) S0ACC=S0ACC+WEIGHT
      IF (N.LT.3.OR.NA.LT.1) RETURN
C---energy fractions against the total momentum
      OS=1/DOT(P,5,5)
      ORS=SQRT(OS)
      DO I=1,N
        E(I)=DOT(P,I,5)*ORS
        XE(I)=E(I)*ORS
      ENDDO

C---coefficients outside each SEMD ball around the back-to-back pair
      CALL SEMD2P(N,P,XE,DSEMD)
      CALL SEMCUT(DCUT)
      DO I=1,NC
        IF (DSEMD.GT.DCUT(I)) THEN
          IF (NA.EQ.1) DEV1(I)=DEV1(I)+WEIGHT
          IF (NA.EQ.2) DEV2(I)=DEV2(I)+WEIGHT
        ENDIF
      ENDDO
      END
C-----------------------------------------------------------------------
C---normalize by the born sum and write the SEMD table
      SUBROUTINE THROUT(NEV)
      IMPLICIT NONE
      INTEGER NEV,I,NC
      PARAMETER (NC=49)
      DOUBLE PRECISION DS1(NC),DQ1(NC),DS2(NC),DQ2(NC),
     $     DEV1(NC),DEV2(NC),S0SUM,S0ACC
      COMMON /SEMTAI/ DS1,DQ1,DS2,DQ2,DEV1,DEV2,S0SUM,S0ACC
      CHARACTER*80 FOUT
      COMMON /THRFIL/ FOUT
      DOUBLE PRECISION A,EA,B,EB,DCUT(NC)
      OPEN (UNIT=41,FILE=FOUT,STATUS='UNKNOWN')
      WRITE (41,'(A,I12,A,E16.8)') '# NEV = ',NEV,'  S0SUM = ',S0SUM

C---semd table: integral of the coefficient outside each ball radius
      CALL SEMCUT(DCUT)
      WRITE (41,'(A)') '# semd'
      WRITE (41,'(A)') '# d_cut Aout errAout Bout errBout'
      DO I=1,NC
        A=DS1(I)/S0SUM
        EA=SQRT(MAX(DQ1(I)/S0SUM**2-A**2/NEV,0D0))
        B=DS2(I)/S0SUM
        EB=SQRT(MAX(DQ2(I)/S0SUM**2-B**2/NEV,0D0))
        WRITE (41,'(5E16.8)') DCUT(I),A,EA,B,EB
      ENDDO
      CLOSE (41)
      END
