/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1763
 * Dataset record id: teacher::codenet_3f0facccb19fe519_variant_b::grounded_direct_v1
 * sample_id: codenet_3f0facccb19fe519_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int neighborhood_score_map(const int *input, int rows, int cols, int in_stride, int *output, int out_stride, int base_bias) {
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return -1;
    }

    int r = 0;
    int nonzero_count = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum9 = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    const int *row_ptr = input + rr * in_stride;
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = row_ptr[cc];
                            if (v == 1) {
                                v = 9;
                            }
                            sum9 += v;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            int center = input[r * in_stride + c];
            if (center == 1) {
                center = 9;
            }

            int mixed = sum9 - center + (center << 1) + base_bias;
            if (mixed < 0) {
                mixed = 0;
            } else if (mixed > 255) {
                mixed = 255;
            }

            output[r * out_stride + c] = mixed;
            if (mixed != 0) {
                nonzero_count++;
            }

            c++;
        }
        r++;
    }

    return nonzero_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_score_map(const int *input, int rows, int cols, int in_stride, int *output, int out_stride, int base_bias)
{
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return -1;
    }

    int scalar_count = 0;

    const int interior = cols - 2;
    const size_t vlmax = (interior > 0) ? __riscv_vsetvl_e32m1((size_t)interior) : 0;
    const vuint32m1_t vid = (interior > 0) ? __riscv_vid_v_u32m1(vlmax) : __riscv_vid_v_u32m1(1);
    vint32m1_t vcnt_acc = (interior > 0) ? __riscv_vmv_v_x_i32m1(0, vlmax) : __riscv_vmv_v_x_i32m1(0, 1);

    for (int r = 0; r < rows; ++r) {
        const int *row_up = (r > 0) ? (input + (r - 1) * in_stride) : (const int *)0;
        const int *row_mid = input + r * in_stride;
        const int *row_dn = (r + 1 < rows) ? (input + (r + 1) * in_stride) : (const int *)0;
        int *out_row = output + r * out_stride;

        if (cols == 1) {
            int sum9 = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    const int *rp = input + rr * in_stride;
                    int v = rp[0];
                    if (v == 1) {
                        v = 9;
                    }
                    sum9 += v;
                }
            }
            int center = row_mid[0];
            if (center == 1) {
                center = 9;
            }
            int mixed = sum9 - center + (center << 1) + base_bias;
            if (mixed < 0) {
                mixed = 0;
            } else if (mixed > 255) {
                mixed = 255;
            }
            out_row[0] = mixed;
            scalar_count += (mixed != 0);
            continue;
        }

        {
            int c = 0;
            int sum9 = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    const int *rp = input + rr * in_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            int v = rp[cc];
                            if (v == 1) {
                                v = 9;
                            }
                            sum9 += v;
                        }
                    }
                }
            }
            int center = row_mid[c];
            if (center == 1) {
                center = 9;
            }
            int mixed = sum9 - center + (center << 1) + base_bias;
            if (mixed < 0) {
                mixed = 0;
            } else if (mixed > 255) {
                mixed = 255;
            }
            out_row[c] = mixed;
            scalar_count += (mixed != 0);
        }

        if (interior > 0) {
            for (int offset = 0; offset < interior; offset += (int)vlmax) {
                const uint32_t remaining = (uint32_t)(interior - offset);
                const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
                const int c = 1 + offset;

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                if (row_up) {
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, row_up + c - 1, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                    v = __riscv_vle32_v_i32m1_m(m_active, row_up + c, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                    v = __riscv_vle32_v_i32m1_m(m_active, row_up + c + 1, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
                }

                vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, row_mid + c - 1, vlmax);
                v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                vint32m1_t vmid = __riscv_vle32_v_i32m1_m(m_active, row_mid + c, vlmax);
                vmid = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vmid, 1, vlmax), vmid, 8, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, vmid, vlmax);

                v = __riscv_vle32_v_i32m1_m(m_active, row_mid + c + 1, vlmax);
                v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                if (row_dn) {
                    v = __riscv_vle32_v_i32m1_m(m_active, row_dn + c - 1, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                    v = __riscv_vle32_v_i32m1_m(m_active, row_dn + c, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);

                    v = __riscv_vle32_v_i32m1_m(m_active, row_dn + c + 1, vlmax);
                    v = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(v, 1, vlmax), v, 8, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
                }

                vint32m1_t vmixed = __riscv_vadd_vv_i32m1(vsum, vmid, vlmax);
                vmixed = __riscv_vadd_vx_i32m1(vmixed, base_bias, vlmax);
                vmixed = __riscv_vmax_vx_i32m1(vmixed, 0, vlmax);
                vmixed = __riscv_vmin_vx_i32m1(vmixed, 255, vlmax);

                __riscv_vse32_v_i32m1_m(m_active, out_row + c, vmixed, vlmax);

                vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vmixed, 0, vlmax);
                vbool32_t m_inc = __riscv_vmand_mm_b32(m_active, m_nz, vlmax);
                vcnt_acc = __riscv_vadd_vx_i32m1_m(m_inc, vcnt_acc, 1, vlmax);
            }
        }

        {
            int c = cols - 1;
            int sum9 = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    const int *rp = input + rr * in_stride;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            int v = rp[cc];
                            if (v == 1) {
                                v = 9;
                            }
                            sum9 += v;
                        }
                    }
                }
            }
            int center = row_mid[c];
            if (center == 1) {
                center = 9;
            }
            int mixed = sum9 - center + (center << 1) + base_bias;
            if (mixed < 0) {
                mixed = 0;
            } else if (mixed > 255) {
                mixed = 255;
            }
            out_row[c] = mixed;
            scalar_count += (mixed != 0);
        }
    }

    if (interior <= 0) {
        return scalar_count;
    }

    const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero1, vlmax);
    return scalar_count + __riscv_vmv_x_s_i32m1_i32(vcnt);
}
