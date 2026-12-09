C---driver: reads NEV, two RANGEN seeds, output stem from stdin
      PROGRAM E2DUMP
      IMPLICIT NONE
      INTEGER NEV,NF,IS1,IS2
      DOUBLE PRECISION EM,R(2)
      CHARACTER*80 FNAME
      EXTERNAL DMPUSR
      READ *,NEV,IS1,IS2
      READ '(A)',FNAME
      R(1)=IS1
      R(2)=IS2
      CALL RANGEN(0,R)
      NF=5
      EM=91.19D0
      CALL DMPIN(FNAME)
      CALL EVENT2(NEV,EM,NF,DMPUSR)
      CALL DMPOUT(NEV)
      END
C-----------------------------------------------------------------------
C---open one stream per parton number, zero the counters
      SUBROUTINE DMPIN(FNAME)
      IMPLICIT NONE
      CHARACTER*80 FNAME
      INTEGER IEV
      DOUBLE PRECISION S0SUM,W2SUM
      COMMON /DMPCOM/ S0SUM,W2SUM,IEV
      CHARACTER*80 FOUT
      COMMON /DMPFIL/ FOUT
      FOUT=FNAME
      OPEN (UNIT=42,FILE=TRIM(FNAME)//'.two',ACCESS='STREAM',
     $     FORM='UNFORMATTED',STATUS='REPLACE')
      OPEN (UNIT=43,FILE=TRIM(FNAME)//'.three',ACCESS='STREAM',
     $     FORM='UNFORMATTED',STATUS='REPLACE')
      OPEN (UNIT=44,FILE=TRIM(FNAME)//'.four',ACCESS='STREAM',
     $     FORM='UNFORMATTED',STATUS='REPLACE')
      S0SUM=0
      W2SUM=0
      IEV=1
      END
C-----------------------------------------------------------------------
C---user routine: three and four parton contributions with momenta, two parton weights summed per event
      SUBROUTINE DMPUSR(N,NA,ITYPE,P,WEIGHT)
      IMPLICIT NONE
      INTEGER N,NA,ITYPE,I,J,IEV
      DOUBLE PRECISION P(4,7),WEIGHT,S0SUM,W2SUM
      COMMON /DMPCOM/ S0SUM,W2SUM,IEV

C---end of event: the summed two parton weight, then the next event number
      IF (N.EQ.0) THEN
        IF (W2SUM.NE.0D0) WRITE (42) IEV,W2SUM
        W2SUM=0
        IEV=IEV+1
        RETURN
      ENDIF

C---born normalization from the order alpha^0 weights
      IF (NA.EQ.0) S0SUM=S0SUM+WEIGHT
      IF (NA.LT.1) RETURN

C---one record per contribution
      IF (N.EQ.2) W2SUM=W2SUM+WEIGHT
      IF (N.EQ.3) WRITE (43) IEV,NA,WEIGHT,((P(I,J),I=1,4),J=1,3)
      IF (N.EQ.4) WRITE (44) IEV,NA,WEIGHT,((P(I,J),I=1,4),J=1,4)
      END
C-----------------------------------------------------------------------
C---close the streams and write the event count and born sum
      SUBROUTINE DMPOUT(NEV)
      IMPLICIT NONE
      INTEGER NEV,IEV
      DOUBLE PRECISION S0SUM,W2SUM
      COMMON /DMPCOM/ S0SUM,W2SUM,IEV
      CHARACTER*80 FOUT
      COMMON /DMPFIL/ FOUT
      CLOSE (42)
      CLOSE (43)
      CLOSE (44)
      OPEN (UNIT=45,FILE=TRIM(FOUT)//'.norm',STATUS='UNKNOWN')
      WRITE (45,'(A,I12,A,E24.16)') '# NEV = ',NEV,'  S0SUM = ',S0SUM
      CLOSE (45)
      END
