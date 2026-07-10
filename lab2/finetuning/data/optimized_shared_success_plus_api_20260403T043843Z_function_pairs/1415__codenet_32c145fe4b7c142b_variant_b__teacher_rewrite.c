/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1415
 * Dataset record id: teacher::codenet_32c145fe4b7c142b_variant_b::grounded_direct_v1
 * sample_id: codenet_32c145fe4b7c142b_variant_b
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
int bucketize_3x3_neighborhoods(
    const int *matrix,
    int rows,
    int cols,
    int stride,
    const int *keys,
    const int *counts,
    int total_added,
    int *out,
    int out_stride)
{
    if (matrix == 0 || keys == 0 || counts == 0 || out == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || out_stride < cols || total_added <= 0) {
        return 0;
    }

    int total_score = 0;

    for (int c = 0; c < cols; ++c) {
        out[c] = 0;
        out[(rows - 1) * out_stride + c] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        out[r * out_stride] = 0;
        out[r * out_stride + (cols - 1)] = 0;

        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = matrix + (r + dr) * stride + (c - 1);
                neighborhood_sum += p[0] + p[1] + p[2];
            }

            int mapped = 0;
            for (int i = total_added - 1; i >= 0; --i) {
                if (neighborhood_sum >= keys[i]) {
                    mapped = counts[i];
                    break;
                }
            }

            out[r * out_stride + c] = mapped;
            total_score += mapped;
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bucketize_3x3_neighborhoods(const int *matrix, int rows, int cols, int stride, const int *keys, const int *counts, int total_added, int *out, int out_stride)
{
    if (matrix == 0 || keys == 0 || counts == 0 || out == 0) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || stride < cols || out_stride < cols || total_added <= 0) {
        return 0;
    }

    int total_score = 0;

    {
        int *top = out;
        int *bot = out + (rows - 1) * out_stride;
        for (int i = 0; i < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(top + i), vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bot + i), vz, vl);
            i += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int *out_row = out + r * out_stride;
        out_row[0] = 0;
        out_row[cols - 1] = 0;

        int inner = cols - 2;
        int c = 1;

        if (inner > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)inner);
            vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            for (; c + (int)vl <= cols - 1; c += (int)vl) {
                const int32_t *row0 = (const int32_t *)(matrix + (r - 1) * stride + (c - 1));
                const int32_t *row1 = (const int32_t *)(matrix + r * stride + (c - 1));
                const int32_t *row2 = (const int32_t *)(matrix + (r + 1) * stride + (c - 1));

                vint32m1_t a0 = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1(row0 + 2, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(row1, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(row1 + 1, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(row1 + 2, vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1(row2, vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(row2 + 1, vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(row2 + 2, vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl), a2, vl);
                vint32m1_t s1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl);
                vint32m1_t s2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(c0, c1, vl), c2, vl);

                vint32m1_t sumv = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(s0, s1, vl), s2, vl);

                vbool32_t matched = __riscv_vmsltu_vx_u32m1_b32(vid, 0, vl);
                vint32m1_t mappedv = __riscv_vmv_v_x_i32m1(0, vl);

                for (int i = total_added - 1; i >= 0; --i) {
                    vbool32_t cond = __riscv_vmsge_vx_i32m1_b32(sumv, keys[i], vl);
                    vbool32_t take = __riscv_vmand_mm_b32(cond, __riscv_vmnot_m_b32(matched, vl), vl);
                    vint32m1_t vval = __riscv_vmv_v_x_i32m1(counts[i], vl);
                    mappedv = __riscv_vmerge_vvm_i32m1(mappedv, vval, take, vl);
                    matched = __riscv_vmor_mm_b32(matched, cond, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), mappedv, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, mappedv, vl);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vl);
            total_score += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }

        for (; c < cols - 1; ++c) {
            int neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = matrix + (r + dr) * stride + (c - 1);
                neighborhood_sum += p[0] + p[1] + p[2];
            }

            int mapped = 0;
            for (int i = total_added - 1; i >= 0; --i) {
                if (neighborhood_sum >= keys[i]) {
                    mapped = counts[i];
                    break;
                }
            }

            out_row[c] = mapped;
            total_score += mapped;
        }
    }

    return total_score;
}
