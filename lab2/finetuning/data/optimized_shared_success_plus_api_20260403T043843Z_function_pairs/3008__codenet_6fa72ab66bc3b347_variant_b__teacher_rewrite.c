/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3008
 * Dataset record id: teacher::codenet_6fa72ab66bc3b347_variant_b::grounded_direct_v1
 * sample_id: codenet_6fa72ab66bc3b347_variant_b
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
void prime_weighted_neighborhood(int rows, int cols, const int a[rows][cols], int out[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int n = a[r][c];
            int is_prime = 1;

            if (n < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; d * d <= n; ++d) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int cnt = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    sum += a[rr][cc];
                    ++cnt;
                }
            }

            out[r][c] = is_prime ? sum : (cnt > 0 ? sum / cnt : 0);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_neighborhood(int rows, int cols, const int a[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int n = a[r][c];
                int is_prime = 1;
                if (n < 2) {
                    is_prime = 0;
                } else {
                    for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
                        if (n % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }

                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int sum = 0;
                int cnt = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == c) {
                            continue;
                        }
                        sum += a[rr][cc];
                        ++cnt;
                    }
                }

                out[r][c] = is_prime ? sum : (cnt > 0 ? sum / cnt : 0);
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int n = a[r][c];
                int is_prime = 1;
                if (n < 2) {
                    is_prime = 0;
                } else {
                    for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
                        if (n % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }

                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int sum = 0;
                int cnt = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == c) {
                            continue;
                        }
                        sum += a[rr][cc];
                        ++cnt;
                    }
                }

                out[r][c] = is_prime ? sum : (cnt > 0 ? sum / cnt : 0);
            }
            continue;
        }

        {
            int c = 0;
            int n = a[r][c];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c;
            int c1 = c + 1;

            int sum = 0;
            int cnt = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    sum += a[rr][cc];
                    ++cnt;
                }
            }

            out[r][c] = is_prime ? sum : (cnt > 0 ? sum / cnt : 0);
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)&a[r - 1][c - 1], vl);
            vint32m1_t top_m = __riscv_vle32_v_i32m1((const int32_t *)&a[r - 1][c], vl);
            vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)&a[r - 1][c + 1], vl);
            vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)&a[r][c - 1], vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)&a[r][c + 1], vl);
            vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c - 1], vl);
            vint32m1_t bot_m = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c], vl);
            vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c + 1], vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(top_l, top_m, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, top_r, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, mid_l, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, mid_r, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, bot_l, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, bot_m, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, bot_r, vl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)&a[r][c], vl);
            vbool32_t mprime = __riscv_vmsgt_vx_i32m1_b32(vcenter, 1, vl);

            vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vcenter, 2, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vcenter, 1, vl);
            vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
            vbool32_t meven_comp = __riscv_vmand_mm_b32(mgt2, meven, vl);
            mprime = __riscv_vmandn_mm_b32(mprime, meven_comp, vl);

            for (int d = 3;; d += 2) {
                int d2 = d * d;
                vbool32_t mcheck = __riscv_vmsge_vx_i32m1_b32(vcenter, d2, vl);
                mcheck = __riscv_vmand_mm_b32(mcheck, mprime, vl);
                if (__riscv_vcpop_m_b32(mcheck, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vcenter, d, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mdiv = __riscv_vmand_mm_b32(mdiv, mcheck, vl);
                mprime = __riscv_vmandn_mm_b32(mprime, mdiv, vl);
            }

            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(sumv, 8, vl);
            vint32m1_t outv = __riscv_vmerge_vvm_i32m1(vavg, sumv, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], outv, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int n = a[r][c_last];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; (long long)d * (long long)d <= (long long)n; ++d) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c_last - 1;
            int c1 = c_last;

            int sum = 0;
            int cnt = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c_last) {
                        continue;
                    }
                    sum += a[rr][cc];
                    ++cnt;
                }
            }

            out[r][c_last] = is_prime ? sum : (cnt > 0 ? sum / cnt : 0);
        }
    }
}
