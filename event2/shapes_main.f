C---driver: reads NEV, two RANGEN seeds, output filename from stdin
      PROGRAM E2SHAPES
      IMPLICIT NONE
      INTEGER NEV,NF,IS1,IS2
      DOUBLE PRECISION EM,R(2)
      CHARACTER*80 FNAME
      EXTERNAL SHPUSR
      READ *,NEV,IS1,IS2
      READ '(A)',FNAME
      R(1)=IS1
      R(2)=IS2
      CALL RANGEN(0,R)
      NF=5
      EM=91.19D0
      CALL SHPIN(FNAME)
      CALL EVENT2(NEV,EM,NF,SHPUSR)
      CALL SHPOUT(NEV)
      END
C-----------------------------------------------------------------------
C---bin ranges, log-spaced tail cuts from 1e-6 to 0.5, zeroed sums
      SUBROUTINE SHPIN(FNAME)
      IMPLICIT NONE
      INCLUDE 'shapes.inc'
      CHARACTER*80 FNAME
      INTEGER I,K
      DOUBLE PRECISION LO(NO),HI(NO)
      DATA LO/0D0,0D0,0D0,0D0,0D0,-1D0,0D0,0D0/
      DATA HI/0.5D0,1D0,0.5D0,0.5D0,0.5D0,1D0,0.4D0,0.2D0/
      FOUT=FNAME
      S0SUM=0
      S0ACC=0
      DO I=1,NC
        CUT(I)=10D0**(-6D0+(5.69897000434D0)*(I-1)/(NC-1))
      ENDDO
      DO K=1,NO
        XLO(K)=LO(K)
        XHI(K)=HI(K)
        DO I=1,NB
          HS1(I,K)=0
          HQ1(I,K)=0
          HS2(I,K)=0
          HQ2(I,K)=0
          EV1(I,K)=0
          EV2(I,K)=0
        ENDDO
        DO I=1,NC
          CS1(I,K)=0
          CQ1(I,K)=0
          CS2(I,K)=0
          CQ2(I,K)=0
          CEV1(I,K)=0
          CEV2(I,K)=0
        ENDDO
      ENDDO
      END
C-----------------------------------------------------------------------
C---normalize by the born sum and write one histogram and tail per shape
      SUBROUTINE SHPOUT(NEV)
      IMPLICIT NONE
      INCLUDE 'shapes.inc'
      INTEGER NEV,I,K
      DOUBLE PRECISION W,A,EA,B,EB
      OPEN (UNIT=41,FILE=FOUT,STATUS='UNKNOWN')
      WRITE (41,'(A,I12,A,E16.8)') '# NEV = ',NEV,'  S0SUM = ',S0SUM
      DO K=1,NO

C---differential coefficients per bin
        W=(XHI(K)-XLO(K))/NB
        WRITE (41,'(A,I3)') '# hist ',K
        DO I=1,NB
          A=HS1(I,K)/S0SUM
          EA=SQRT(MAX(HQ1(I,K)/S0SUM**2-A**2/NEV,0D0))
          B=HS2(I,K)/S0SUM
          EB=SQRT(MAX(HQ2(I,K)/S0SUM**2-B**2/NEV,0D0))
          WRITE (41,'(6E16.8)') XLO(K)+(I-1)*W,XLO(K)+I*W,A,EA,B,EB
        ENDDO

C---integral of the coefficient above each cut
        WRITE (41,'(A,I3)') '# tail ',K
        DO I=1,NC
          A=CS1(I,K)/S0SUM
          EA=SQRT(MAX(CQ1(I,K)/S0SUM**2-A**2/NEV,0D0))
          B=CS2(I,K)/S0SUM
          EB=SQRT(MAX(CQ2(I,K)/S0SUM**2-B**2/NEV,0D0))
          WRITE (41,'(5E16.8)') CUT(I),A,EA,B,EB
        ENDDO
      ENDDO
      CLOSE (41)
      END
