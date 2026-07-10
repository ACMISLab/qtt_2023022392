/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2899
 * Dataset record id: teacher::codenet_6ab29f575b6dbae3_variant_a::grounded_direct_v1
 * sample_id: codenet_6ab29f575b6dbae3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long reduce_sparse_overlap_product(const int *index_a, const int *exp_a, int len_a,
                                        const int *index_b, const int *exp_b, int len_b,
                                        const int *base_table, int base_len,
                                        long long clamp_value) {
    const int *pa_idx = index_a;
    const int *pa_exp = exp_a;
    const int *pb_idx = index_b;
    const int *pb_exp = exp_b;
    int remain_a = len_a;
    int remain_b = len_b;
    long long product = 1;

    if (clamp_value < 1) {
        clamp_value = 1;
    }

    while (remain_a > 0 && remain_b > 0) {
        int ka = *pa_idx;
        int kb = *pb_idx;

        if (ka == kb) {
            if (ka >= 0 && ka < base_len) {
                int times = (*pa_exp < *pb_exp) ? *pa_exp : *pb_exp;
                int factor = *(base_table + ka);

                if (factor > 1 && times > 0) {
                    for (int t = 0; t < times; ++t) {
                        if (product > clamp_value / factor) {
                            return clamp_value;
                        }
                        product *= factor;
                    }
                }
            }
            ++pa_idx;
            ++pa_exp;
            --remain_a;
            ++pb_idx;
            ++pb_exp;
            --remain_b;
        } else if (ka < kb) {
            ++pa_idx;
            ++pa_exp;
            --remain_a;
        } else {
            ++pb_idx;
            ++pb_exp;
            --remain_b;
        }
    }

    return product;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_sparse_overlap_product(const int *index_a, const int *exp_a, int len_a, const int *index_b, const int *exp_b, int len_b, const int *base_table, int base_len, long long clamp_value)
{
    const int *pa_idx = index_a;
    const int *pa_exp = exp_a;
    const int *pb_idx = index_b;
    const int *pb_exp = exp_b;
    int remain_a = len_a;
    int remain_b = len_b;
    long long product = 1;

    if (clamp_value < 1) {
        clamp_value = 1;
    }

    while (remain_a > 0 && remain_b > 0) {
        int ka = *pa_idx;
        int kb = *pb_idx;

        if (ka == kb) {
            if (ka >= 0 && ka < base_len) {
                int ea = *pa_exp;
                int eb = *pb_exp;
                int times = (ea < eb) ? ea : eb;
                int factor = base_table[ka];

                if (factor > 1 && times > 0) {
                    long long p = product;
                    long long f = (long long)factor;
                    int t = times;
                    while (t > 0) {
                        if (t & 1) {
                            if (p > clamp_value / f) {
                                return clamp_value;
                            }
                            p *= f;
                        }
                        t >>= 1;
                        if (t) {
                            if (f > clamp_value / f) {
                                f = clamp_value + 1;
                            } else {
                                f *= f;
                            }
                        }
                    }
                    product = p;
                }
            }
            ++pa_idx;
            ++pa_exp;
            --remain_a;
            ++pb_idx;
            ++pb_exp;
            --remain_b;
        } else if (ka < kb) {
            int target = kb;
            while (remain_a > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain_a);
                vint32m1_t va = __riscv_vle32_v_i32m1(pa_idx, vl);
                vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(va, target, vl);
                long first_ge = __riscv_vfirst_m_b32(ge, vl);
                size_t step = (first_ge < 0) ? vl : (size_t)first_ge;
                if (step == 0) {
                    break;
                }
                pa_idx += step;
                pa_exp += step;
                remain_a -= (int)step;
                if (first_ge >= 0) {
                    break;
                }
            }
        } else {
            int target = ka;
            while (remain_b > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain_b);
                vint32m1_t vb = __riscv_vle32_v_i32m1(pb_idx, vl);
                vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vb, target, vl);
                long first_ge = __riscv_vfirst_m_b32(ge, vl);
                size_t step = (first_ge < 0) ? vl : (size_t)first_ge;
                if (step == 0) {
                    break;
                }
                pb_idx += step;
                pb_exp += step;
                remain_b -= (int)step;
                if (first_ge >= 0) {
                    break;
                }
            }
        }
    }

    return product;
}
