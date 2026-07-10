/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0290
 * Dataset record id: teacher::codenet_0034c2a764422f71_variant_b::grounded_direct_v1
 * sample_id: codenet_0034c2a764422f71_variant_b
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
long long gcd_neighborhood_accumulate(const int *matrix, int rows, int cols, int *out_map) {
    if (!matrix || !out_map || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            long long center = matrix[idx];
            if (center < 0) {
                center = -center;
            }

            long long local_sum = 0;
            int k = 0;
            while (k < 4) {
                int nr = r;
                int nc = c;
                if (k == 0) nr = r - 1;
                else if (k == 1) nr = r + 1;
                else if (k == 2) nc = c - 1;
                else nc = c + 1;

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    long long neighbor = matrix[nr * cols + nc];
                    if (neighbor < 0) {
                        neighbor = -neighbor;
                    }

                    long long a = center;
                    long long b = neighbor;
                    while (a != 0 && b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }

                    local_sum += (a == 0) ? b : a;
                }
                k++;
            }

            out_map[idx] = (int)local_sum;
            total += local_sum;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long gcd_neighborhood_accumulate(const int *matrix, int rows, int cols, int *out_map)
{
    if (!matrix || !out_map || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int idx = r * cols + c;
                long long center = matrix[idx];
                if (center < 0) {
                    center = -center;
                }

                long long local_sum = 0;
                for (int k = 0; k < 4; k++) {
                    int nr = r;
                    int nc = c;
                    if (k == 0) {
                        nr = r - 1;
                    } else if (k == 1) {
                        nr = r + 1;
                    } else if (k == 2) {
                        nc = c - 1;
                    } else {
                        nc = c + 1;
                    }

                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                        long long neighbor = matrix[nr * cols + nc];
                        if (neighbor < 0) {
                            neighbor = -neighbor;
                        }

                        long long a = center;
                        long long b = neighbor;
                        while (a != 0 && b != 0) {
                            long long rem = a % b;
                            a = b;
                            b = rem;
                        }
                        local_sum += (a == 0) ? b : a;
                    }
                }

                out_map[idx] = (int)local_sum;
                total += local_sum;
            }
        }
        return total;
    }

    for (int c = 0; c < cols; c++) {
        int r = 0;
        int idx = c;
        long long center = matrix[idx];
        if (center < 0) {
            center = -center;
        }

        long long local_sum = 0;
        for (int k = 0; k < 4; k++) {
            int nr = r;
            int nc = c;
            if (k == 0) {
                nr = r - 1;
            } else if (k == 1) {
                nr = r + 1;
            } else if (k == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                long long neighbor = matrix[nr * cols + nc];
                if (neighbor < 0) {
                    neighbor = -neighbor;
                }

                long long a = center;
                long long b = neighbor;
                while (a != 0 && b != 0) {
                    long long rem = a % b;
                    a = b;
                    b = rem;
                }
                local_sum += (a == 0) ? b : a;
            }
        }

        out_map[idx] = (int)local_sum;
        total += local_sum;
    }

    for (int r = 1; r < rows - 1; r++) {
        {
            int c = 0;
            int idx = r * cols;
            long long center = matrix[idx];
            if (center < 0) {
                center = -center;
            }

            long long local_sum = 0;
            for (int k = 0; k < 4; k++) {
                int nr = r;
                int nc = c;
                if (k == 0) {
                    nr = r - 1;
                } else if (k == 1) {
                    nr = r + 1;
                } else if (k == 2) {
                    nc = c - 1;
                } else {
                    nc = c + 1;
                }

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    long long neighbor = matrix[nr * cols + nc];
                    if (neighbor < 0) {
                        neighbor = -neighbor;
                    }

                    long long a = center;
                    long long b = neighbor;
                    while (a != 0 && b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    local_sum += (a == 0) ? b : a;
                }
            }

            out_map[idx] = (int)local_sum;
            total += local_sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int *row_up = matrix + (r - 1) * cols + c;
            const int *row_center = matrix + r * cols + c;
            const int *row_down = matrix + (r + 1) * cols + c;
            const int *row_left = matrix + r * cols + (c - 1);
            const int *row_right = matrix + r * cols + (c + 1);

            vint32m1_t vcen_i = __riscv_vle32_v_i32m1(row_center, vl);
            vint32m1_t vup_i = __riscv_vle32_v_i32m1(row_up, vl);
            vint32m1_t vdown_i = __riscv_vle32_v_i32m1(row_down, vl);
            vint32m1_t vleft_i = __riscv_vle32_v_i32m1(row_left, vl);
            vint32m1_t vright_i = __riscv_vle32_v_i32m1(row_right, vl);

            vbool32_t cneg = __riscv_vmslt_vx_i32m1_b32(vcen_i, 0, vl);
            vuint32m1_t c_u = __riscv_vreinterpret_v_i32m1_u32m1(vcen_i);
            vuint32m1_t c_u_neg = __riscv_vrsub_vx_u32m1(c_u, 0, vl);
            vuint32m1_t center = __riscv_vmerge_vvm_u32m1(c_u, c_u_neg, cneg, vl);

            vbool32_t uneg = __riscv_vmslt_vx_i32m1_b32(vup_i, 0, vl);
            vuint32m1_t up_u = __riscv_vreinterpret_v_i32m1_u32m1(vup_i);
            vuint32m1_t up_u_neg = __riscv_vrsub_vx_u32m1(up_u, 0, vl);
            vuint32m1_t up = __riscv_vmerge_vvm_u32m1(up_u, up_u_neg, uneg, vl);

            vbool32_t dneg = __riscv_vmslt_vx_i32m1_b32(vdown_i, 0, vl);
            vuint32m1_t down_u = __riscv_vreinterpret_v_i32m1_u32m1(vdown_i);
            vuint32m1_t down_u_neg = __riscv_vrsub_vx_u32m1(down_u, 0, vl);
            vuint32m1_t down = __riscv_vmerge_vvm_u32m1(down_u, down_u_neg, dneg, vl);

            vbool32_t lneg = __riscv_vmslt_vx_i32m1_b32(vleft_i, 0, vl);
            vuint32m1_t left_u = __riscv_vreinterpret_v_i32m1_u32m1(vleft_i);
            vuint32m1_t left_u_neg = __riscv_vrsub_vx_u32m1(left_u, 0, vl);
            vuint32m1_t left = __riscv_vmerge_vvm_u32m1(left_u, left_u_neg, lneg, vl);

            vbool32_t rneg = __riscv_vmslt_vx_i32m1_b32(vright_i, 0, vl);
            vuint32m1_t right_u = __riscv_vreinterpret_v_i32m1_u32m1(vright_i);
            vuint32m1_t right_u_neg = __riscv_vrsub_vx_u32m1(right_u, 0, vl);
            vuint32m1_t right = __riscv_vmerge_vvm_u32m1(right_u, right_u_neg, rneg, vl);

            vuint32m1_t a0 = center;
            vuint32m1_t b0 = up;
            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a0, 0, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b0, 0, vl);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
                if (__riscv_vfirst_m_b32(active, vl) < 0) {
                    break;
                }
                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a0, b0, vl);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);
                a0 = __riscv_vremu_vv_u32m1_m(do_a, a0, b0, vl);
                b0 = __riscv_vremu_vv_u32m1_m(do_b, b0, a0, vl);
            }
            vuint32m1_t g_up = __riscv_vadd_vv_u32m1(a0, b0, vl);

            vuint32m1_t a1 = center;
            vuint32m1_t b1 = down;
            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a1, 0, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b1, 0, vl);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
                if (__riscv_vfirst_m_b32(active, vl) < 0) {
                    break;
                }
                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a1, b1, vl);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);
                a1 = __riscv_vremu_vv_u32m1_m(do_a, a1, b1, vl);
                b1 = __riscv_vremu_vv_u32m1_m(do_b, b1, a1, vl);
            }
            vuint32m1_t g_down = __riscv_vadd_vv_u32m1(a1, b1, vl);

            vuint32m1_t a2 = center;
            vuint32m1_t b2 = left;
            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a2, 0, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b2, 0, vl);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
                if (__riscv_vfirst_m_b32(active, vl) < 0) {
                    break;
                }
                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a2, b2, vl);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);
                a2 = __riscv_vremu_vv_u32m1_m(do_a, a2, b2, vl);
                b2 = __riscv_vremu_vv_u32m1_m(do_b, b2, a2, vl);
            }
            vuint32m1_t g_left = __riscv_vadd_vv_u32m1(a2, b2, vl);

            vuint32m1_t a3 = center;
            vuint32m1_t b3 = right;
            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a3, 0, vl);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b3, 0, vl);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
                if (__riscv_vfirst_m_b32(active, vl) < 0) {
                    break;
                }
                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a3, b3, vl);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);
                a3 = __riscv_vremu_vv_u32m1_m(do_a, a3, b3, vl);
                b3 = __riscv_vremu_vv_u32m1_m(do_b, b3, a3, vl);
            }
            vuint32m1_t g_right = __riscv_vadd_vv_u32m1(a3, b3, vl);

            vuint32m1_t local_u32 = __riscv_vadd_vv_u32m1(g_up, g_down, vl);
            local_u32 = __riscv_vadd_vv_u32m1(local_u32, g_left, vl);
            local_u32 = __riscv_vadd_vv_u32m1(local_u32, g_right, vl);

            vint32m1_t outv = __riscv_vreinterpret_v_u32m1_i32m1(local_u32);
            __riscv_vse32_v_i32m1(out_map + r * cols + c, outv, vl);

            vuint64m2_t sum64 = __riscv_vwcvtu_x_x_v_u64m2(g_up, vl);
            sum64 = __riscv_vadd_vv_u64m2(sum64, __riscv_vwcvtu_x_x_v_u64m2(g_down, vl), vl);
            sum64 = __riscv_vadd_vv_u64m2(sum64, __riscv_vwcvtu_x_x_v_u64m2(g_left, vl), vl);
            sum64 = __riscv_vadd_vv_u64m2(sum64, __riscv_vwcvtu_x_x_v_u64m2(g_right, vl), vl);

            vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);
            vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(sum64, vzero, vl);
            uint64_t partial = 0;
            __riscv_vse64_v_u64m1(&partial, vred, 1);
            total += (long long)partial;

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int idx = r * cols + c;
            long long center = matrix[idx];
            if (center < 0) {
                center = -center;
            }

            long long local_sum = 0;
            for (int k = 0; k < 4; k++) {
                int nr = r;
                int nc = c;
                if (k == 0) {
                    nr = r - 1;
                } else if (k == 1) {
                    nr = r + 1;
                } else if (k == 2) {
                    nc = c - 1;
                } else {
                    nc = c + 1;
                }

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    long long neighbor = matrix[nr * cols + nc];
                    if (neighbor < 0) {
                        neighbor = -neighbor;
                    }

                    long long a = center;
                    long long b = neighbor;
                    while (a != 0 && b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    local_sum += (a == 0) ? b : a;
                }
            }

            out_map[idx] = (int)local_sum;
            total += local_sum;
        }
    }

    for (int c = 0; c < cols; c++) {
        int r = rows - 1;
        int idx = r * cols + c;
        long long center = matrix[idx];
        if (center < 0) {
            center = -center;
        }

        long long local_sum = 0;
        for (int k = 0; k < 4; k++) {
            int nr = r;
            int nc = c;
            if (k == 0) {
                nr = r - 1;
            } else if (k == 1) {
                nr = r + 1;
            } else if (k == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                long long neighbor = matrix[nr * cols + nc];
                if (neighbor < 0) {
                    neighbor = -neighbor;
                }

                long long a = center;
                long long b = neighbor;
                while (a != 0 && b != 0) {
                    long long rem = a % b;
                    a = b;
                    b = rem;
                }
                local_sum += (a == 0) ? b : a;
            }
        }

        out_map[idx] = (int)local_sum;
        total += local_sum;
    }

    return total;
}
