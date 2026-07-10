/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3019
 * Dataset record id: teacher::codenet_6fe95d804ad085f6_variant_a::grounded_direct_v1
 * sample_id: codenet_6fe95d804ad085f6_variant_a
 * split: train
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
long long count_target_quads_strided(const int *values, int length, int stride, int target) {
    int freq[10] = {0};
    long long total = 0;

    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; i += stride) {
        int v = values[i];
        if ((unsigned)v < 10u) {
            freq[v] += 1;
        }
    }

    for (int a = 0; a <= 9; ++a) {
        if (a > target) {
            break;
        }
        if (freq[a] == 0) {
            continue;
        }

        for (int b = a; b <= 9; ++b) {
            int ab = a + b;
            if (ab > target) {
                break;
            }
            if (freq[b] == 0) {
                continue;
            }

            for (int c = b; c <= 9; ++c) {
                int abc = ab + c;
                if (abc > target) {
                    break;
                }
                if (freq[c] == 0) {
                    continue;
                }

                for (int d = c; d <= 9; ++d) {
                    int sum = abc + d;
                    if (sum > target) {
                        break;
                    }
                    if (sum != target || freq[d] == 0) {
                        continue;
                    }

                    int fa = freq[a], fb = freq[b], fc = freq[c], fd = freq[d];
                    long long ways = 0;

                    if (a == d) {
                        if (fa >= 4) {
                            ways = (long long)fa * (fa - 1) * (fa - 2) * (fa - 3) / 24;
                        }
                    } else if (a == c) {
                        if (fa >= 3) {
                            ways = (long long)fa * (fa - 1) * (fa - 2) / 6 * fd;
                        }
                    } else if (b == d) {
                        if (fd >= 3) {
                            ways = (long long)fd * (fd - 1) * (fd - 2) / 6 * fa;
                        }
                    } else if (a == b && c == d) {
                        if (fa >= 2 && fc >= 2) {
                            ways = ((long long)fa * (fa - 1) / 2) * ((long long)fc * (fc - 1) / 2);
                        }
                    } else if (a == b) {
                        if (fa >= 2) {
                            ways = (long long)fa * (fa - 1) / 2 * fc * fd;
                        }
                    } else if (b == c) {
                        if (fb >= 2) {
                            ways = (long long)fb * (fb - 1) / 2 * fa * fd;
                        }
                    } else if (c == d) {
                        if (fc >= 2) {
                            ways = (long long)fc * (fc - 1) / 2 * fa * fb;
                        }
                    } else {
                        ways = (long long)fa * fb * fc * fd;
                    }

                    total += ways;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_target_quads_strided(const int *values, int length, int stride, int target)
{
    int freq[10] = {0};
    long long total = 0;

    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    {
        int sample_count = 1 + (length - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvlmax_e32m1();

        vuint32m1_t acc0 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc1 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc2 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc3 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc4 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc5 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc6 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc7 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc8 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t acc9 = __riscv_vmv_v_x_u32m1(0, vlmax);

        int processed = 0;
        while (processed < sample_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - processed));
            const int *base = values + (ptrdiff_t)processed * stride;
            vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);

            acc0 = __riscv_vadd_vv_u32m1(acc0, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 0, vl), vl), vl);
            acc1 = __riscv_vadd_vv_u32m1(acc1, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 1, vl), vl), vl);
            acc2 = __riscv_vadd_vv_u32m1(acc2, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 2, vl), vl), vl);
            acc3 = __riscv_vadd_vv_u32m1(acc3, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 3, vl), vl), vl);
            acc4 = __riscv_vadd_vv_u32m1(acc4, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 4, vl), vl), vl);
            acc5 = __riscv_vadd_vv_u32m1(acc5, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 5, vl), vl), vl);
            acc6 = __riscv_vadd_vv_u32m1(acc6, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 6, vl), vl), vl);
            acc7 = __riscv_vadd_vv_u32m1(acc7, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 7, vl), vl), vl);
            acc8 = __riscv_vadd_vv_u32m1(acc8, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 8, vl), vl), vl);
            acc9 = __riscv_vadd_vv_u32m1(acc9, __riscv_vmerge_vxm_u32m1(zero, 1u, __riscv_vmseq_vx_i32m1_b32(vv, 9, vl), vl), vl);

            processed += (int)vl;
        }

        vuint32m1_t red_init = __riscv_vmv_v_x_u32m1(0, vlmax);
        freq[0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc0, red_init, vlmax));
        freq[1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc1, red_init, vlmax));
        freq[2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc2, red_init, vlmax));
        freq[3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc3, red_init, vlmax));
        freq[4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc4, red_init, vlmax));
        freq[5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc5, red_init, vlmax));
        freq[6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc6, red_init, vlmax));
        freq[7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc7, red_init, vlmax));
        freq[8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc8, red_init, vlmax));
        freq[9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(acc9, red_init, vlmax));
    }

    for (int a = 0; a <= 9; ++a) {
        if (a > target) {
            break;
        }
        if (freq[a] == 0) {
            continue;
        }

        for (int b = a; b <= 9; ++b) {
            int ab = a + b;
            if (ab > target) {
                break;
            }
            if (freq[b] == 0) {
                continue;
            }

            for (int c = b; c <= 9; ++c) {
                int abc = ab + c;
                if (abc > target) {
                    break;
                }
                if (freq[c] == 0) {
                    continue;
                }

                for (int d = c; d <= 9; ++d) {
                    int sum = abc + d;
                    if (sum > target) {
                        break;
                    }
                    if (sum != target || freq[d] == 0) {
                        continue;
                    }

                    int fa = freq[a], fb = freq[b], fc = freq[c], fd = freq[d];
                    long long ways = 0;

                    if (a == d) {
                        if (fa >= 4) {
                            ways = (long long)fa * (fa - 1) * (fa - 2) * (fa - 3) / 24;
                        }
                    } else if (a == c) {
                        if (fa >= 3) {
                            ways = (long long)fa * (fa - 1) * (fa - 2) / 6 * fd;
                        }
                    } else if (b == d) {
                        if (fd >= 3) {
                            ways = (long long)fd * (fd - 1) * (fd - 2) / 6 * fa;
                        }
                    } else if (a == b && c == d) {
                        if (fa >= 2 && fc >= 2) {
                            ways = ((long long)fa * (fa - 1) / 2) * ((long long)fc * (fc - 1) / 2);
                        }
                    } else if (a == b) {
                        if (fa >= 2) {
                            ways = (long long)fa * (fa - 1) / 2 * fc * fd;
                        }
                    } else if (b == c) {
                        if (fb >= 2) {
                            ways = (long long)fb * (fb - 1) / 2 * fa * fd;
                        }
                    } else if (c == d) {
                        if (fc >= 2) {
                            ways = (long long)fc * (fc - 1) / 2 * fa * fb;
                        }
                    } else {
                        ways = (long long)fa * fb * fc * fd;
                    }

                    total += ways;
                }
            }
        }
    }

    return total;
}
