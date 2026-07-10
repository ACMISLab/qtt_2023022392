/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4231
 * Dataset record id: teacher::codenet_a25433f0648ed4f2_variant_b::grounded_direct_v1
 * sample_id: codenet_a25433f0648ed4f2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_pruned_blocks(const int src[10][10], int f, int s, int out[10][10]) {
    int written = 0;

    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 10; ++c) {
            out[r][c] = 0;
        }
    }

    if (f < -1) {
        f = -1;
    }
    if (f >= 9) {
        return 0;
    }

    for (int r = 0; r < 10; ++r) {
        int sum = 0;
        for (int c = f + 1; c < 10; ++c) {
            int block = src[r][c];
            if (r > 0) {
                block += src[r - 1][c];
            }
            if (c > 0) {
                block += src[r][c - 1];
            }
            if (r > 0 && c > 0) {
                block += src[r - 1][c - 1];
            }

            sum += block;
            if (sum > s) {
                break;
            }

            if (r > 0 && c > f + 1) {
                out[r][c] = out[r - 1][c - 1] + sum;
            } else {
                out[r][c] = sum;
            }
            ++written;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_pruned_blocks(const int src[10][10], int f, int s, int out[10][10])
{
    int written = 0;

    for (int r = 0; r < 10; ++r) {
        int c0 = 0;
        while (c0 < 10) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - c0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c0], vz, vl);
            c0 += (int)vl;
        }
    }

    if (f < -1) {
        f = -1;
    }
    if (f >= 9) {
        return 0;
    }

    const int start = f + 1;

    for (int r = 0; r < 10; ++r) {
        int sum = 0;

        for (int c = start; c < 10; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - c));

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);

            vint32m1_t vblock = vcenter;
            vint32m1_t vup = vzero;
            if (r > 0) {
                vup = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c], vl);
                vblock = __riscv_vadd_vv_i32m1(vblock, vup, vl);
            }

            if (c > 0) {
                const vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c - 1], vl);
                vblock = __riscv_vadd_vv_i32m1(vblock, vleft, vl);
                if (r > 0) {
                    const vint32m1_t vupleft =
                        __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c - 1], vl);
                    vblock = __riscv_vadd_vv_i32m1(vblock, vupleft, vl);
                }
            } else {
                const vint32m1_t vleft = __riscv_vslideup_vx_i32m1(vzero, vcenter, 1, vl);
                vblock = __riscv_vadd_vv_i32m1(vblock, vleft, vl);
                if (r > 0) {
                    const vint32m1_t vupleft = __riscv_vslideup_vx_i32m1(vzero, vup, 1, vl);
                    vblock = __riscv_vadd_vv_i32m1(vblock, vupleft, vl);
                }
            }

            vint32m1_t vscan = vblock;
            for (size_t off = 1; off < vl; off <<= 1) {
                const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, vscan, off, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, shifted, vl);
            }
            vscan = __riscv_vadd_vx_i32m1(vscan, sum, vl);

            const vbool32_t mexceed = __riscv_vmsgt_vx_i32m1_b32(vscan, s, vl);
            const long first_exceed = __riscv_vfirst_m_b32(mexceed, vl);
            const unsigned keep = (first_exceed < 0) ? (unsigned)vl : (unsigned)first_exceed;

            vint32m1_t vout = vscan;
            if (r > 0) {
                if (c == start) {
                    vint32m1_t vdiag;
                    if (c > 0) {
                        vdiag = __riscv_vle32_v_i32m1((const int32_t *)&out[r - 1][c - 1], vl);
                    } else {
                        const vint32m1_t vprev =
                            __riscv_vle32_v_i32m1((const int32_t *)&out[r - 1][0], vl);
                        vdiag = __riscv_vslideup_vx_i32m1(vzero, vprev, 1, vl);
                    }

                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vbool32_t mgt0 = __riscv_vmsne_vx_u32m1_b32(vid, 0u, vl);
                    vout = __riscv_vadd_vv_i32m1_m(mgt0, vout, vdiag, vl);
                } else {
                    const vint32m1_t vdiag = __riscv_vle32_v_i32m1((const int32_t *)&out[r - 1][c - 1], vl);
                    vout = __riscv_vadd_vv_i32m1(vout, vdiag, vl);
                }
            }

            if (keep) {
                if (keep < (unsigned)vl) {
                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vbool32_t mkeep = __riscv_vmsltu_vx_u32m1_b32(vid, keep, vl);
                    __riscv_vse32_v_i32m1_m(mkeep, (int32_t *)&out[r][c], vout, vl);
                } else {
                    __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vout, vl);
                }
            }

            written += (int)keep;

            if (keep < (unsigned)vl) {
                break;
            }

            const size_t last = vl - 1;
            sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vscan, last, vl));
            c += (int)vl;
        }
    }

    return written;
}
