/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0377
 * Dataset record id: teacher::codenet_06495c9cdc71e395_variant_b::grounded_direct_v1
 * sample_id: codenet_06495c9cdc71e395_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int rank_compare_blocked_matrix(const unsigned char *matA, int rowsA, int colsA,
                                const unsigned char *matB, int rowsB, int colsB,
                                const int *rankLut, int rankSize) {
    if (matA == 0 || matB == 0 || rankLut == 0 || rankSize <= 0 ||
        rowsA <= 0 || colsA <= 0 || rowsB <= 0 || colsB <= 0) {
        return 0;
    }

    int commonRows = rowsA < rowsB ? rowsA : rowsB;
    int commonCols = colsA < colsB ? colsA : colsB;

    if (commonRows > 1 && commonCols > 1) {
        for (int r = 0; r < commonRows - 1; ++r) {
            const unsigned char *aTop = matA + r * colsA;
            const unsigned char *aBot = aTop + colsA;
            const unsigned char *bTop = matB + r * colsB;
            const unsigned char *bBot = bTop + colsB;

            for (int c = 0; c < commonCols - 1; ++c) {
                int blockA = aTop[c] + aTop[c + 1] + aBot[c] + aBot[c + 1];
                int blockB = bTop[c] + bTop[c + 1] + bBot[c] + bBot[c + 1];
                int diff = rankLut[blockA % rankSize] - rankLut[blockB % rankSize];

                if (diff < 0) {
                    return 1;
                }
                if (diff > 0) {
                    return 0;
                }
            }
        }
    } else {
        for (int r = 0; r < commonRows; ++r) {
            const unsigned char *rowA = matA + r * colsA;
            const unsigned char *rowB = matB + r * colsB;

            for (int c = 0; c < commonCols; ++c) {
                int diff = rankLut[rowA[c] % rankSize] - rankLut[rowB[c] % rankSize];
                if (diff < 0) {
                    return 1;
                }
                if (diff > 0) {
                    return 0;
                }
            }
        }
    }

    long long areaA = (long long)rowsA * (long long)colsA;
    long long areaB = (long long)rowsB * (long long)colsB;
    return areaA <= areaB;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rank_compare_blocked_matrix(const unsigned char *matA, int rowsA, int colsA, const unsigned char *matB, int rowsB, int colsB, const int *rankLut, int rankSize)
{
    if (matA == 0 || matB == 0 || rankLut == 0 || rankSize <= 0 ||
        rowsA <= 0 || colsA <= 0 || rowsB <= 0 || colsB <= 0) {
        return 0;
    }

    int commonRows = rowsA < rowsB ? rowsA : rowsB;
    int commonCols = colsA < colsB ? colsA : colsB;
    uint32_t rankSize_u = (uint32_t)rankSize;

    if (commonRows > 1 && commonCols > 1) {
        for (int r = 0; r < commonRows - 1; ++r) {
            const uint8_t *aTop = (const uint8_t *)(matA + r * colsA);
            const uint8_t *aBot = aTop + colsA;
            const uint8_t *bTop = (const uint8_t *)(matB + r * colsB);
            const uint8_t *bBot = bTop + colsB;

            int width = commonCols - 1;
            int c = 0;
            while (c < width) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));

                vuint8mf4_t at0 = __riscv_vle8_v_u8mf4(aTop + c, vl);
                vuint8mf4_t at1 = __riscv_vle8_v_u8mf4(aTop + c + 1, vl);
                vuint8mf4_t ab0 = __riscv_vle8_v_u8mf4(aBot + c, vl);
                vuint8mf4_t ab1 = __riscv_vle8_v_u8mf4(aBot + c + 1, vl);

                vuint8mf4_t bt0 = __riscv_vle8_v_u8mf4(bTop + c, vl);
                vuint8mf4_t bt1 = __riscv_vle8_v_u8mf4(bTop + c + 1, vl);
                vuint8mf4_t bb0 = __riscv_vle8_v_u8mf4(bBot + c, vl);
                vuint8mf4_t bb1 = __riscv_vle8_v_u8mf4(bBot + c + 1, vl);

                vuint32m1_t a0 = __riscv_vzext_vf4_u32m1(at0, vl);
                vuint32m1_t a1 = __riscv_vzext_vf4_u32m1(at1, vl);
                vuint32m1_t a2 = __riscv_vzext_vf4_u32m1(ab0, vl);
                vuint32m1_t a3 = __riscv_vzext_vf4_u32m1(ab1, vl);

                vuint32m1_t b0 = __riscv_vzext_vf4_u32m1(bt0, vl);
                vuint32m1_t b1 = __riscv_vzext_vf4_u32m1(bt1, vl);
                vuint32m1_t b2 = __riscv_vzext_vf4_u32m1(bb0, vl);
                vuint32m1_t b3 = __riscv_vzext_vf4_u32m1(bb1, vl);

                vuint32m1_t sumA = __riscv_vadd_vv_u32m1(a0, a1, vl);
                sumA = __riscv_vadd_vv_u32m1(sumA, a2, vl);
                sumA = __riscv_vadd_vv_u32m1(sumA, a3, vl);

                vuint32m1_t sumB = __riscv_vadd_vv_u32m1(b0, b1, vl);
                sumB = __riscv_vadd_vv_u32m1(sumB, b2, vl);
                sumB = __riscv_vadd_vv_u32m1(sumB, b3, vl);

                vuint32m1_t idxA = __riscv_vremu_vx_u32m1(sumA, rankSize_u, vl);
                vuint32m1_t idxB = __riscv_vremu_vx_u32m1(sumB, rankSize_u, vl);
                idxA = __riscv_vsll_vx_u32m1(idxA, 2, vl);
                idxB = __riscv_vsll_vx_u32m1(idxB, 2, vl);

                vbool32_t all = __riscv_vmset_m_b32(vl);
                vint32m1_t rA = __riscv_vluxei32_v_i32m1_m(all, rankLut, idxA, vl);
                vint32m1_t rB = __riscv_vluxei32_v_i32m1_m(all, rankLut, idxB, vl);
                vint32m1_t diff = __riscv_vsub_vv_i32m1(rA, rB, vl);

                vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(diff, 0, vl);
                long first = __riscv_vfirst_m_b32(mismatch, vl);
                if (first >= 0) {
                    int d = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(diff, (size_t)first, vl));
                    return (d < 0) ? 1 : 0;
                }

                c += (int)vl;
            }
        }
    } else {
        for (int r = 0; r < commonRows; ++r) {
            const uint8_t *rowA = (const uint8_t *)(matA + r * colsA);
            const uint8_t *rowB = (const uint8_t *)(matB + r * colsB);

            int c = 0;
            while (c < commonCols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(commonCols - c));

                vuint8mf4_t a8 = __riscv_vle8_v_u8mf4(rowA + c, vl);
                vuint8mf4_t b8 = __riscv_vle8_v_u8mf4(rowB + c, vl);
                vuint32m1_t a32 = __riscv_vzext_vf4_u32m1(a8, vl);
                vuint32m1_t b32 = __riscv_vzext_vf4_u32m1(b8, vl);

                vuint32m1_t idxA = __riscv_vremu_vx_u32m1(a32, rankSize_u, vl);
                vuint32m1_t idxB = __riscv_vremu_vx_u32m1(b32, rankSize_u, vl);
                idxA = __riscv_vsll_vx_u32m1(idxA, 2, vl);
                idxB = __riscv_vsll_vx_u32m1(idxB, 2, vl);

                vbool32_t all = __riscv_vmset_m_b32(vl);
                vint32m1_t rA = __riscv_vluxei32_v_i32m1_m(all, rankLut, idxA, vl);
                vint32m1_t rB = __riscv_vluxei32_v_i32m1_m(all, rankLut, idxB, vl);
                vint32m1_t diff = __riscv_vsub_vv_i32m1(rA, rB, vl);

                vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(diff, 0, vl);
                long first = __riscv_vfirst_m_b32(mismatch, vl);
                if (first >= 0) {
                    int d = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(diff, (size_t)first, vl));
                    return (d < 0) ? 1 : 0;
                }

                c += (int)vl;
            }
        }
    }

    long long areaA = (long long)rowsA * (long long)colsA;
    long long areaB = (long long)rowsB * (long long)colsB;
    return areaA <= areaB;
}
