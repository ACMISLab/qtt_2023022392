/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1657
 * Dataset record id: teacher::codenet_3afc484537de0d93_variant_b::grounded_direct_v1
 * sample_id: codenet_3afc484537de0d93_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
void compute_blocked_widest_paths(
    int n,
    int tile,
    const unsigned short weights[n][n],
    unsigned short best[n][n],
    unsigned char reachable[n][n])
{
    int i, j, k, ib, jb;

    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = n;
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            unsigned short w = weights[i][j];
            best[i][j] = w;
            reachable[i][j] = (unsigned char)(w > 0);
        }
        if (best[i][i] == 0) {
            best[i][i] = 65535u;
        }
        reachable[i][i] = 1u;
    }

    for (k = 0; k < n; ++k) {
        for (ib = 0; ib < n; ib += tile) {
            int i_end = ib + tile;
            if (i_end > n) {
                i_end = n;
            }

            for (jb = 0; jb < n; jb += tile) {
                int j_end = jb + tile;
                if (j_end > n) {
                    j_end = n;
                }

                for (i = ib; i < i_end; ++i) {
                    unsigned short left;

                    if (!reachable[i][k]) {
                        continue;
                    }

                    left = best[i][k];
                    for (j = jb; j < j_end; ++j) {
                        unsigned short right, candidate;

                        if (!reachable[k][j]) {
                            continue;
                        }

                        right = best[k][j];
                        candidate = (left < right) ? left : right;

                        if (candidate > best[i][j]) {
                            best[i][j] = candidate;
                        }
                        if (candidate > 0) {
                            reachable[i][j] = 1u;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_widest_paths(int n,
                                  int tile,
                                  const unsigned short weights[n][n],
                                  unsigned short best[n][n],
                                  unsigned char reachable[n][n])
{
    if (n <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = n;
    }

    for (int i = 0; i < n; ++i) {
        int j = 0;
        while (j < n) {
            __SIZE_TYPE__ vl = (__SIZE_TYPE__)__riscv_vsetvl_e16m4((__SIZE_TYPE__)(n - j));

            vuint16m4_t vw = __riscv_vle16_v_u16m4(&weights[i][j], vl);
            __riscv_vse16_v_u16m4(&best[i][j], vw, vl);

            vbool4_t mw = __riscv_vmsne_vx_u16m4_b4(vw, 0, vl);
            vuint8m2_t vzero = __riscv_vmv_v_x_u8m2(0, vl);
            vuint8m2_t vr = __riscv_vmerge_vxm_u8m2(vzero, 1, mw, vl);
            __riscv_vse8_v_u8m2(&reachable[i][j], vr, vl);

            j += (int)vl;
        }

        if (best[i][i] == 0) {
            best[i][i] = 65535u;
        }
        reachable[i][i] = 1u;
    }

    for (int k = 0; k < n; ++k) {
        for (int ib = 0; ib < n; ib += tile) {
            int i_end = ib + tile;
            if (i_end > n) {
                i_end = n;
            }

            for (int jb = 0; jb < n; jb += tile) {
                int j_end = jb + tile;
                if (j_end > n) {
                    j_end = n;
                }

                for (int i = ib; i < i_end; ++i) {
                    if (!reachable[i][k]) {
                        continue;
                    }

                    unsigned short left = best[i][k];
                    int j = jb;

                    while (j < j_end) {
                        __SIZE_TYPE__ vl = (__SIZE_TYPE__)__riscv_vsetvl_e16m4((__SIZE_TYPE__)(j_end - j));

                        vuint8m2_t vrk = __riscv_vle8_v_u8m2(&reachable[k][j], vl);
                        vbool4_t mrk = __riscv_vmsne_vx_u8m2_b4(vrk, 0, vl);

                        vuint16m4_t vright = __riscv_vle16_v_u16m4(&best[k][j], vl);
                        vuint16m4_t vcur = __riscv_vle16_v_u16m4(&best[i][j], vl);

                        vuint16m4_t vcand = __riscv_vminu_vx_u16m4(vright, left, vl);

                        vuint16m4_t vcand_masked = __riscv_vmerge_vvm_u16m4(vcur, vcand, mrk, vl);
                        vbool4_t mgt = __riscv_vmsltu_vv_u16m4_b4(vcur, vcand_masked, vl);
                        vuint16m4_t vbest = __riscv_vmerge_vvm_u16m4(vcur, vcand_masked, mgt, vl);
                        __riscv_vse16_v_u16m4(&best[i][j], vbest, vl);

                        vuint16m4_t vzero16 = __riscv_vmv_v_x_u16m4(0, vl);
                        vuint16m4_t vcand2 = __riscv_vmerge_vvm_u16m4(vzero16, vcand, mrk, vl);
                        vbool4_t mset = __riscv_vmsne_vx_u16m4_b4(vcand2, 0, vl);

                        vuint8m2_t vri = __riscv_vle8_v_u8m2(&reachable[i][j], vl);
                        vuint8m2_t vnewri = __riscv_vmerge_vxm_u8m2(vri, 1, mset, vl);
                        __riscv_vse8_v_u8m2(&reachable[i][j], vnewri, vl);

                        j += (int)vl;
                    }
                }
            }
        }
    }
}
