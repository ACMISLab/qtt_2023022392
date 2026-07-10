/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4483
 * Dataset record id: teacher::codenet_acd850f0084f704d_variant_b::grounded_direct_v1
 * sample_id: codenet_acd850f0084f704d_variant_b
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
int accumulate_step_neighborhood(const int *src, int rows, int cols, int src_stride, int *heat, int heat_stride) {
    if (src == 0 || heat == 0 || rows <= 0 || cols <= 0 || src_stride < cols || heat_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            heat[r * heat_stride + c] = 0;
        }
    }

    int activated = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int step = src[r * src_stride + c];
            if (step < 2) {
                continue;
            }

            for (int cc = c + step; cc < cols; cc += step) {
                int idx = r * heat_stride + cc;
                if (heat[idx] == 0) {
                    ++activated;
                }
                heat[idx] += 1;
            }

            for (int rr = r + step; rr < rows; rr += step) {
                int idx = rr * heat_stride + c;
                if (heat[idx] == 0) {
                    ++activated;
                }
                heat[idx] += 1;
            }
        }
    }

    int clustered = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int local_sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    local_sum += heat[rr * heat_stride + cc];
                }
            }

            if (heat[r * heat_stride + c] > 0 && local_sum >= 4) {
                ++clustered;
            }
        }
    }

    return activated + clustered;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_step_neighborhood(const int *src, int rows, int cols, int src_stride, int *heat, int heat_stride) {
    if (src == 0 || heat == 0 || rows <= 0 || cols <= 0 || src_stride < cols || heat_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *hrow = heat + r * heat_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(hrow + c, z, vl);
            c += (int)vl;
        }
    }

    int activated = 0;
    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * src_stride;
        for (int c = 0; c < cols; ++c) {
            int step = srow[c];
            if (step < 2) {
                continue;
            }

            for (int cc = c + step; cc < cols; cc += step) {
                int idx = r * heat_stride + cc;
                if (heat[idx] == 0) {
                    ++activated;
                }
                heat[idx] += 1;
            }

            for (int rr = r + step; rr < rows; rr += step) {
                int idx = rr * heat_stride + c;
                if (heat[idx] == 0) {
                    ++activated;
                }
                heat[idx] += 1;
            }
        }
    }

    int clustered = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int *hrow = heat + r * heat_stride;

        if (cols == 1) {
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                local_sum += heat[rr * heat_stride];
            }
            if (hrow[0] > 0 && local_sum >= 4) {
                ++clustered;
            }
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    local_sum += heat[rr * heat_stride + cc];
                }
            }
            if (hrow[c] > 0 && local_sum >= 4) {
                ++clustered;
            }
        }

        int c = 1;
        if (c + 1 < cols) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    int *rowp = heat + rr * heat_stride;
                    vint32m1_t lv = __riscv_vle32_v_i32m1(rowp + c - 1, vl);
                    vint32m1_t mv = __riscv_vle32_v_i32m1(rowp + c, vl);
                    vint32m1_t rv = __riscv_vle32_v_i32m1(rowp + c + 1, vl);
                    vint32m1_t rowsum = __riscv_vadd_vv_i32m1(lv, mv, vl);
                    rowsum = __riscv_vadd_vv_i32m1(rowsum, rv, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, rowsum, vl);
                }

                vint32m1_t centerv = __riscv_vle32_v_i32m1(hrow + c, vl);
                vbool32_t m_center = __riscv_vmsgt_vx_i32m1_b32(centerv, 0, vl);
                vbool32_t m_sum = __riscv_vmsge_vx_i32m1_b32(sumv, 4, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_center, m_sum, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);

                c += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
            clustered += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }

        for (; c < cols; ++c) {
            int c0 = c - 1;
            int c1 = c;
            if (c + 1 < cols) {
                c1 = c + 1;
            }
            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    local_sum += heat[rr * heat_stride + cc];
                }
            }
            if (hrow[c] > 0 && local_sum >= 4) {
                ++clustered;
            }
        }
    }

    return activated + clustered;
}
