/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3849
 * Dataset record id: teacher::codenet_9378dea36e072fd4_variant_b::grounded_direct_v1
 * sample_id: codenet_9378dea36e072fd4_variant_b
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
int check_partitioned_neighborhood_trend(const int *matrix, int rows, int cols, unsigned int column_mask) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        long long prev_zero = 0;
        long long prev_one = 0;
        int seen_zero = 0;
        int seen_one = 0;

        for (int c = 0; c < cols; ++c) {
            long long neighborhood = matrix[r * cols + c];

            if (r > 0) {
                neighborhood += matrix[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                neighborhood += matrix[(r + 1) * cols + c];
            }
            if (c > 0) {
                neighborhood += matrix[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                neighborhood += matrix[r * cols + (c + 1)];
            }

            if (((column_mask >> (c & 31)) & 1u) != 0u) {
                if (seen_one && neighborhood < prev_one) {
                    return 0;
                }
                prev_one = neighborhood;
                seen_one = 1;
            } else {
                if (seen_zero && neighborhood < prev_zero) {
                    return 0;
                }
                prev_zero = neighborhood;
                seen_zero = 1;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_partitioned_neighborhood_trend(const int *matrix, int rows, int cols, unsigned int column_mask)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    uint32_t bit_table[32];
    for (int b = 0; b < 32; ++b) {
        bit_table[b] = (column_mask >> b) & 1u;
    }

    for (int r = 0; r < rows; ++r) {
        long long prev_zero = 0;
        long long prev_one = 0;
        int seen_zero = 0;
        int seen_one = 0;

        const int *row_ptr = matrix + (size_t)r * (size_t)cols;
        const int *up_ptr = (r > 0) ? (matrix + (size_t)(r - 1) * (size_t)cols) : 0;
        const int *down_ptr = (r + 1 < rows) ? (matrix + (size_t)(r + 1) * (size_t)cols) : 0;

        {
            long long neighborhood = (long long)row_ptr[0];
            if (up_ptr) {
                neighborhood += (long long)up_ptr[0];
            }
            if (down_ptr) {
                neighborhood += (long long)down_ptr[0];
            }
            if (cols > 1) {
                neighborhood += (long long)row_ptr[1];
            }

            if (((column_mask >> 0) & 1u) != 0u) {
                if (seen_one && neighborhood < prev_one) {
                    return 0;
                }
                prev_one = neighborhood;
                seen_one = 1;
            } else {
                if (seen_zero && neighborhood < prev_zero) {
                    return 0;
                }
                prev_zero = neighborhood;
                seen_zero = 1;
            }
        }

        int c = 1;
        while (c + 1 < cols) {
            size_t avl = (size_t)(cols - 1 - c);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);

            vint64m2_t v_neighborhood = __riscv_vsext_vf2_i64m2(v_center, vl);
            v_neighborhood =
                __riscv_vadd_vv_i64m2(v_neighborhood, __riscv_vsext_vf2_i64m2(v_left, vl), vl);
            v_neighborhood =
                __riscv_vadd_vv_i64m2(v_neighborhood, __riscv_vsext_vf2_i64m2(v_right, vl), vl);

            if (up_ptr) {
                vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(up_ptr + c), vl);
                v_neighborhood =
                    __riscv_vadd_vv_i64m2(v_neighborhood, __riscv_vsext_vf2_i64m2(v_up, vl), vl);
            }
            if (down_ptr) {
                vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(down_ptr + c), vl);
                v_neighborhood = __riscv_vadd_vv_i64m2(v_neighborhood,
                                                      __riscv_vsext_vf2_i64m2(v_down, vl),
                                                      vl);
            }

            vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vidx, (uint32_t)c, vl);
            vuint32m1_t vres = __riscv_vand_vx_u32m1(vcol, 31u, vl);
            vres = __riscv_vsll_vx_u32m1(vres, 2, vl);
            vuint32m1_t vbits = __riscv_vloxei32_v_u32m1(bit_table, vres, vl);
            vbool32_t m_one = __riscv_vmsne_vx_u32m1_b32(vbits, 0u, vl);

            size_t ones = __riscv_vcpop_m_b32(m_one, vl);
            if (ones) {
                vint64m2_t v_one = __riscv_vcompress_vm_i64m2(v_neighborhood, m_one, vl);
                size_t vl_one = __riscv_vsetvl_e64m2(ones);
                long long prev = seen_one ? prev_one : (-0x7fffffffffffffffLL - 1);
                vint64m2_t v_prev = __riscv_vslide1up_vx_i64m2(v_one, prev, vl_one);
                vbool32_t m_bad = __riscv_vmslt_vv_i64m2_b32(v_one, v_prev, vl_one);
                if (__riscv_vcpop_m_b32(m_bad, vl_one) != 0) {
                    return 0;
                }

                vint64m2_t v_last = __riscv_vslidedown_vx_i64m2(v_one, ones - 1, vl_one);
                prev_one = __riscv_vmv_x_s_i64m2_i64(v_last);
                seen_one = 1;
            }

            vbool32_t m_zero = __riscv_vmnot_m_b32(m_one, vl);
            size_t zeros = __riscv_vcpop_m_b32(m_zero, vl);
            if (zeros) {
                vint64m2_t v_zero = __riscv_vcompress_vm_i64m2(v_neighborhood, m_zero, vl);
                size_t vl_zero = __riscv_vsetvl_e64m2(zeros);
                long long prev = seen_zero ? prev_zero : (-0x7fffffffffffffffLL - 1);
                vint64m2_t v_prev = __riscv_vslide1up_vx_i64m2(v_zero, prev, vl_zero);
                vbool32_t m_bad = __riscv_vmslt_vv_i64m2_b32(v_zero, v_prev, vl_zero);
                if (__riscv_vcpop_m_b32(m_bad, vl_zero) != 0) {
                    return 0;
                }

                vint64m2_t v_last = __riscv_vslidedown_vx_i64m2(v_zero, zeros - 1, vl_zero);
                prev_zero = __riscv_vmv_x_s_i64m2_i64(v_last);
                seen_zero = 1;
            }

            c += (int)vl;
        }

        if (cols > 1) {
            int last = cols - 1;
            long long neighborhood = (long long)row_ptr[last];
            if (up_ptr) {
                neighborhood += (long long)up_ptr[last];
            }
            if (down_ptr) {
                neighborhood += (long long)down_ptr[last];
            }
            neighborhood += (long long)row_ptr[last - 1];

            if (((column_mask >> (last & 31)) & 1u) != 0u) {
                if (seen_one && neighborhood < prev_one) {
                    return 0;
                }
                prev_one = neighborhood;
                seen_one = 1;
            } else {
                if (seen_zero && neighborhood < prev_zero) {
                    return 0;
                }
                prev_zero = neighborhood;
                seen_zero = 1;
            }
        }
    }

    return 1;
}
