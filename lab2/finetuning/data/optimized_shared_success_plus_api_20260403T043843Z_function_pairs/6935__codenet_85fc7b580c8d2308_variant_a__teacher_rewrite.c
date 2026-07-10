/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6935
 * Dataset record id: teacher::codenet_85fc7b580c8d2308_variant_a::grounded_direct_v1
 * sample_id: codenet_85fc7b580c8d2308_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_strided_pythagorean_triplets(const int *arr, int n, int stride, int *best_hyp_index) {
    if (best_hyp_index) {
        *best_hyp_index = -1;
    }
    if (arr == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    int count = 0;
    long long best_score = -1;

    for (int i = 0; i < n - 2; ++i) {
        int oi = i * stride;
        long long a = arr[oi];
        long long a2 = a * a;

        for (int j = i + 1; j < n - 1; ++j) {
            int oj = j * stride;
            long long b = arr[oj];
            long long b2 = b * b;

            for (int k = j + 1; k < n; ++k) {
                int ok = k * stride;
                long long c = arr[ok];
                long long c2 = c * c;

                int hyp_idx = -1;
                long long hyp2 = 0;

                if (a2 + b2 == c2) {
                    hyp_idx = k;
                    hyp2 = c2;
                } else if (a2 + c2 == b2) {
                    hyp_idx = j;
                    hyp2 = b2;
                } else if (b2 + c2 == a2) {
                    hyp_idx = i;
                    hyp2 = a2;
                }

                if (hyp_idx >= 0) {
                    ++count;
                    long long score = hyp2 + a2 + b2 + c2;
                    if (score > best_score) {
                        best_score = score;
                        if (best_hyp_index) {
                            *best_hyp_index = hyp_idx;
                        }
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>

int count_strided_pythagorean_triplets(const int *arr, int n, int stride, int *best_hyp_index) {
    if (best_hyp_index) {
        *best_hyp_index = -1;
    }
    if (arr == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    int count = 0;
    long long best_score = -1;

    for (int i = 0; i < n - 2; ++i) {
        int oi = i * stride;
        long long a = arr[oi];
        long long a2 = a * a;

        for (int j = i + 1; j < n - 1; ++j) {
            int oj = j * stride;
            long long b = arr[oj];
            long long b2 = b * b;

            if (a2 == 0 || b2 == 0 || a2 == b2) {
                for (int k = j + 1; k < n; ++k) {
                    int ok = k * stride;
                    long long c = arr[ok];
                    long long c2 = c * c;

                    int hyp_idx = -1;
                    long long hyp2 = 0;

                    if (a2 + b2 == c2) {
                        hyp_idx = k;
                        hyp2 = c2;
                    } else if (a2 + c2 == b2) {
                        hyp_idx = j;
                        hyp2 = b2;
                    } else if (b2 + c2 == a2) {
                        hyp_idx = i;
                        hyp2 = a2;
                    }

                    if (hyp_idx >= 0) {
                        ++count;
                        long long score = hyp2 + a2 + b2 + c2;
                        if (score > best_score) {
                            best_score = score;
                            if (best_hyp_index) {
                                *best_hyp_index = hyp_idx;
                            }
                        }
                    }
                }
                continue;
            }

            long long t1 = a2 + b2;
            int hyp_pos_idx = (b2 > a2) ? j : i;
            long long hyp2_pos = (b2 > a2) ? b2 : a2;
            long long tpos = (b2 > a2) ? (b2 - a2) : (a2 - b2);

            int k0 = j + 1;
            if (k0 >= n) {
                continue;
            }

            size_t span = (size_t)(n - k0);
            size_t vlmax64 = __riscv_vsetvl_e64m2(span);
            size_t vlmax32 = __riscv_vsetvl_e32m1(vlmax64);
            vint32m1_t vcnt1 = __riscv_vmv_v_x_i32m1(0, vlmax32);
            vint32m1_t vcntp = __riscv_vmv_v_x_i32m1(0, vlmax32);

            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

            int k = k0;
            while (k < n) {
                size_t remain = (size_t)(n - k);
                size_t vl = __riscv_vsetvl_e64m2(remain);
                vl = __riscv_vsetvl_e32m1(vl);

                const int *base = arr + (size_t)k * (size_t)stride;
                vint32m1_t vc = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                __riscv_vsetvl_e64m2(vl);
                vint64m2_t vc2 = __riscv_vwmul_vv_i64m2(vc, vc, vl);
                vbool32_t m1 = __riscv_vmseq_vx_i64m2_b32(vc2, t1, vl);
                vbool32_t mp = __riscv_vmseq_vx_i64m2_b32(vc2, tpos, vl);

                __riscv_vsetvl_e32m1(vl);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                vcnt1 = __riscv_vadd_vv_i32m1(vcnt1, __riscv_vmerge_vxm_i32m1(ones, 0, m1, vl), vl);
                vcntp = __riscv_vadd_vv_i32m1(vcntp, __riscv_vmerge_vxm_i32m1(ones, 0, mp, vl), vl);

                k += (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax32);
            int c1 = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt1, __riscv_vmv_v_x_i32m1(0, 1), vlmax32));
            int cp = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcntp, __riscv_vmv_v_x_i32m1(0, 1), vlmax32));
            count += c1 + cp;

            if (cp > 0) {
                long long score = 3 * hyp2_pos;
                if (score > best_score) {
                    best_score = score;
                    if (best_hyp_index) {
                        *best_hyp_index = hyp_pos_idx;
                    }
                }
            }

            if (c1 > 0) {
                long long score = 3 * t1;
                if (score > best_score) {
                    for (int kk = k0; kk < n; ++kk) {
                        long long c = arr[kk * stride];
                        long long c2 = c * c;
                        if (c2 == t1) {
                            best_score = score;
                            if (best_hyp_index) {
                                *best_hyp_index = kk;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    return count;
}
