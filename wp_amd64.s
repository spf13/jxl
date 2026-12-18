//go:build amd64 && !noasm

#include "go_asm.h"
#include "textflag.h"

// Frame locals: the four neighbor errors of the weighted predictor.
#define teW 0(SP)
#define teN 8(SP)
#define teNW 16(SP)
#define teNE 24(SP)

// ERRW computes errorWeight of the 32-bit error sum in R8 for weight w at
// off(SI), leaving the weight in R8: shift = max(bits.Len64(sum+1)-6, 0),
// then 4 + (w*divLookup[(sum>>shift)&63])>>shift.
#define ERRW(off) \
	LEAQ    1(R8), CX            \
	BSRQ    CX, CX               \
	XORL    R9, R9               \
	SUBQ    $5, CX               \
	CMOVQLT R9, CX               \
	SHRL    CX, R8               \
	ANDL    $63, R8              \
	LEAQ    ·divLookup(SB), R9   \
	MOVL    (R9)(R8*4), R8       \
	IMULL   off(SI), R8          \
	SHRL    CX, R8               \
	ADDL    $4, R8

// ABS sets R to |R| using T.
#define ABS(R, T) \
	MOVQ R, T  \
	SARQ $63, T \
	XORQ T, R  \
	SUBQ T, R

// func wpPredict(s *wpState, x int, d *predData) (int64, int32)
//
// wpPredict is wpState.predictAndPropertyGo with every value in a register
// and no bounds checks; the caller keeps x in [0, s.xsize) and beginRow has
// pointed curPE, prevPE, curErr and prevErr at the row pair. The arithmetic,
// 64-bit throughout, is the Go version's step for step, so the results are
// identical for every bit depth. The default-coefficient small-error case
// reads the same tables the Go version does.
TEXT ·wpPredict(SB), NOSPLIT, $32-36
	MOVQ s+0(FP), SI
	MOVQ x+8(FP), BX
	MOVQ wpState_xsize(SI), R8

	// R11 = posNE, R12 = posNW.
	LEAQ    1(BX), R11
	CMPQ    R11, R8
	CMOVQGE BX, R11
	LEAQ    -1(BX), R12
	XORL    CX, CX
	TESTQ   BX, BX
	CMOVQEQ CX, R12

	// X0 = errN + errNE + errNW, four uint32 lanes.
	MOVQ  wpState_prevPE(SI), AX
	MOVQ  BX, CX
	SHLQ  $4, CX
	MOVOU (AX)(CX*1), X0
	MOVQ  R11, CX
	SHLQ  $4, CX
	MOVOU (AX)(CX*1), X1
	PADDL X1, X0
	MOVQ  R12, CX
	SHLQ  $4, CX
	MOVOU (AX)(CX*1), X1
	PADDL X1, X0

	// The true errors around x.
	MOVQ    wpState_curErr(SI), AX
	MOVLQSX (AX)(BX*4), CX
	MOVQ    CX, teW
	MOVQ    wpState_prevErr(SI), AX
	LEAQ    1(BX), CX
	MOVLQSX (AX)(CX*4), CX
	MOVQ    CX, teN
	LEAQ    1(R12), CX
	MOVLQSX (AX)(CX*4), CX
	MOVQ    CX, teNW
	LEAQ    1(R11), CX
	MOVLQSX (AX)(CX*4), CX
	MOVQ    CX, teNE

	// R10..R13 = the four error weights.
	MOVBLZX wpState_defaultW(SI), AX
	TESTL   AX, AX
	JEQ     generic

	// The default coefficients and every error sum below 256: read the
	// tabulated weights. R15 = e0 | e1<<32, DX = e2 | e3<<32.
	MOVQ    X0, AX
	MOVQ    AX, CX
	SHRQ    $32, CX
	ORL     CX, AX
	PSHUFD  $0xee, X0, X1
	MOVQ    X1, DX
	MOVQ    DX, CX
	SHRQ    $32, CX
	ORL     CX, DX
	ORL     DX, AX
	CMPL    AX, $256
	JHS     generic

	MOVQ   X0, AX
	MOVL   AX, R8
	LEAQ   ·errWeight13(SB), R15
	MOVL   (R15)(R8*4), R10
	SHRQ   $32, AX
	MOVL   AX, R8
	LEAQ   ·errWeight12(SB), R15
	MOVL   (R15)(R8*4), R11
	PSHUFD $0xee, X0, X1
	MOVQ   X1, AX
	MOVL   AX, R8
	MOVL   (R15)(R8*4), R12
	SHRQ   $32, AX
	MOVL   AX, R8
	MOVL   (R15)(R8*4), R13

	JMP scale

generic:
	MOVQ   X0, AX
	PSHUFD $0xee, X0, X1
	MOVQ   X1, BX
	MOVL   AX, R8
	ERRW(wpState_w+0)
	MOVL   R8, R10
	SHRQ   $32, AX
	MOVL   AX, R8
	ERRW(wpState_w+4)
	MOVL   R8, R11
	MOVL   BX, R8
	ERRW(wpState_w+8)
	MOVL   R8, R12
	SHRQ   $32, BX
	MOVL   BX, R8
	ERRW(wpState_w+12)
	MOVL   R8, R13

scale:
	// Scale the weights to five bits: sh = bits.Len64(total) - 5.
	MOVQ R10, AX
	ADDQ R11, AX
	ADDQ R12, AX
	ADDQ R13, AX
	BSRQ AX, CX
	SUBQ $4, CX
	SHRL CX, R10
	SHRL CX, R11
	SHRL CX, R12
	SHRL CX, R13
	MOVQ R10, BX
	ADDQ R11, BX
	ADDQ R12, BX
	ADDQ R13, BX

	// AX = n, DX = w, R8 = ne, all scaled by predExtraBits.
	MOVQ    d+16(FP), DI
	MOVLQSX predData_top(DI), AX
	SHLQ    $3, AX
	MOVLQSX predData_left(DI), DX
	SHLQ    $3, DX
	MOVLQSX predData_topright(DI), R8
	SHLQ    $3, R8

	// p0 = w + ne - n; R9 accumulates the weighted sum.
	LEAQ  (DX)(R8*1), R9
	SUBQ  AX, R9
	MOVQ  R9, wpState_prediction+0(SI)
	IMULQ R10, R9

	// p1 = n - (((teN + teW + teNE) * p1c) >> 5); CX = teN + teW.
	MOVQ  teN, CX
	ADDQ  teW, CX
	MOVQ  CX, R10
	ADDQ  teNE, R10
	IMULQ wpState_p1c(SI), R10
	SARQ  $5, R10
	NEGQ  R10
	ADDQ  AX, R10
	MOVQ  R10, wpState_prediction+8(SI)
	IMULQ R11, R10
	ADDQ  R10, R9

	// p2 = w - (((teN + teW + teNW) * p2c) >> 5).
	MOVQ  CX, R10
	ADDQ  teNW, R10
	IMULQ wpState_p2c(SI), R10
	SARQ  $5, R10
	MOVQ  DX, R11
	SUBQ  R10, R11
	MOVQ  R11, wpState_prediction+16(SI)
	IMULQ R12, R11
	ADDQ  R11, R9

	// p3 = n - ((teNW*c0 + teN*c1 + teNE*c2 + (nn-n)*c3 + (nw-w)*c4) >> 5).
	MOVQ    teNW, R10
	IMULQ   wpState_p3c+0(SI), R10
	MOVQ    teN, R11
	IMULQ   wpState_p3c+8(SI), R11
	ADDQ    R11, R10
	MOVQ    teNE, R11
	IMULQ   wpState_p3c+16(SI), R11
	ADDQ    R11, R10
	MOVLQSX predData_toptop(DI), R11
	SHLQ    $3, R11
	SUBQ    AX, R11
	IMULQ   wpState_p3c+24(SI), R11
	ADDQ    R11, R10
	MOVLQSX predData_topleft(DI), R11
	SHLQ    $3, R11
	SUBQ    DX, R11
	IMULQ   wpState_p3c+32(SI), R11
	ADDQ    R11, R10
	SARQ    $5, R10
	MOVQ    AX, R11
	SUBQ    R10, R11
	MOVQ    R11, wpState_prediction+24(SI)
	IMULQ   R13, R11
	ADDQ    R11, R9

	// pred = (((weightSum >> 1) - 1 + sum) * divLookup[(weightSum-1)&63]) >> 24.
	MOVQ  BX, R10
	SARQ  $1, R10
	DECQ  R10
	ADDQ  R10, R9
	LEAQ  -1(BX), R10
	ANDQ  $63, R10
	LEAQ  ·divLookup(SB), R11
	MOVL  (R11)(R10*4), R10
	IMULQ R10, R9
	SARQ  $24, R9

	// Clamp to the range of w, ne and n when ((teN^teW) | (teN^teNW)) <= 0:
	// teN shares its sign bit with both teW and teNW, as in predict.go.
	MOVQ teN, R10
	MOVQ R10, R11
	XORQ teW, R10
	XORQ teNW, R11
	ORQ  R11, R10
	JGT  noclamp

	MOVQ    DX, R10
	CMPQ    R8, R10
	CMOVQGT R8, R10
	CMPQ    AX, R10
	CMOVQGT AX, R10
	MOVQ    DX, R11
	CMPQ    R8, R11
	CMOVQLT R8, R11
	CMPQ    AX, R11
	CMOVQLT AX, R11
	CMPQ    R9, R10
	CMOVQGT R10, R9
	CMPQ    R9, R11
	CMOVQLT R11, R9

noclamp:
	MOVQ R9, wpState_pred(SI)
	ADDQ $3, R9
	SARQ $3, R9
	MOVQ R9, ret+24(FP)

	// The property is the error of largest magnitude, the first on ties.
	MOVQ    teW, AX
	MOVQ    AX, BX
	ABS(BX, CX)
	MOVQ    teN, DX
	MOVQ    DX, R8
	ABS(R8, CX)
	CMPQ    R8, BX
	CMOVQGT DX, AX
	CMOVQGT R8, BX
	MOVQ    teNW, DX
	MOVQ    DX, R8
	ABS(R8, CX)
	CMPQ    R8, BX
	CMOVQGT DX, AX
	CMOVQGT R8, BX
	MOVQ    teNE, DX
	MOVQ    DX, R8
	ABS(R8, CX)
	CMPQ    R8, BX
	CMOVQGT DX, AX
	MOVL    AX, ret1+32(FP)
	RET

DATA wpRound<>+0(SB)/8, $3
GLOBL wpRound<>(SB), RODATA|NOPTR, $8

DATA wpPack<>+0(SB)/4, $0
DATA wpPack<>+4(SB)/4, $2
DATA wpPack<>+8(SB)/4, $4
DATA wpPack<>+12(SB)/4, $6
DATA wpPack<>+16(SB)/4, $0
DATA wpPack<>+20(SB)/4, $2
DATA wpPack<>+24(SB)/4, $4
DATA wpPack<>+28(SB)/4, $6
GLOBL wpPack<>(SB), RODATA|NOPTR, $32

// func wpUpdateAVX2(s *wpState, correct int32, x int)
//
// wpUpdateAVX2 is updateErrorsGo with the four sub-predictor errors in the
// 64-bit lanes of one register: |prediction[i] - val| rounded down by
// predExtraBits, stored at curPE[x] and added into prevPE[x+1]. The caller
// keeps x in [0, s.xsize) and beginRow has pointed the row windows.
TEXT ·wpUpdateAVX2(SB), NOSPLIT, $0-24
	MOVQ    s+0(FP), SI
	MOVLQSX correct+8(FP), AX
	SHLQ    $3, AX
	MOVQ    x+16(FP), BX

	// curErr[x+1] = int32(pred - val)
	MOVQ wpState_pred(SI), CX
	SUBQ AX, CX
	MOVQ wpState_curErr(SI), DX
	LEAQ 1(BX), R11
	MOVL CX, (DX)(R11*4)

	MOVQ          AX, X1
	VPBROADCASTQ  X1, Y1
	VMOVDQU       wpState_prediction(SI), Y0
	VPSUBQ        Y1, Y0, Y0
	VPXOR         Y2, Y2, Y2
	VPCMPGTQ      Y0, Y2, Y2
	VPXOR         Y2, Y0, Y0
	VPSUBQ        Y2, Y0, Y0
	VPBROADCASTQ  wpRound<>(SB), Y1
	VPADDQ        Y1, Y0, Y0
	VPSRLQ        $3, Y0, Y0
	VMOVDQU       wpPack<>(SB), Y1
	VPERMD        Y0, Y1, Y0

	MOVQ    wpState_curPE(SI), DX
	MOVQ    BX, R11
	SHLQ    $4, R11
	VMOVDQU X0, (DX)(R11*1)
	MOVQ    wpState_prevPE(SI), DX
	LEAQ    1(BX), R11
	SHLQ    $4, R11
	VPADDD  (DX)(R11*1), X0, X0
	VMOVDQU X0, (DX)(R11*1)
	VZEROUPPER
	RET
