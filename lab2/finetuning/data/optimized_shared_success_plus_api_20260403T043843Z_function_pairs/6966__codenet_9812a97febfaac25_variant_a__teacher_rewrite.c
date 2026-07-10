/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6966
 * Dataset record id: teacher::codenet_9812a97febfaac25_variant_a::grounded_direct_v1
 * sample_id: codenet_9812a97febfaac25_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int filter_stride_primes(const int *data, int n, int stride, int *selected, int selected_cap) {
    if (!data || n <= 0 || stride <= 0) {
        return 0;
    }
    if (selected_cap < 0) {
        selected_cap = 0;
    }
    if (selected_cap > 0 && !selected) {
        return 0;
    }

    int stored = 0;
    int score = 0;

    for (int i = 0; i < n; ++i) {
        const int *ptr = data + i * stride;
        int number = ptr[0];
        int is_prime = 1;

        if (number < 2) {
            is_prime = 0;
        } else if (number != 2 && number != 3) {
            if ((number % 2 == 0) || (number % 3 == 0)) {
                is_prime = 0;
            } else {
                for (int k = 1; (long long)(6 * k - 1) * (6 * k - 1) <= (long long)number; ++k) {
                    int d1 = 6 * k - 1;
                    int d2 = d1 + 2;
                    if ((number % d1 == 0) || (number % d2 == 0)) {
                        is_prime = 0;
                        break;
                    }
                }
            }
        }

        if (is_prime) {
            score += number;
            if (stored < selected_cap) {
                selected[stored] = number;
                ++stored;
            }
        } else if (stored > 0 && number > 0) {
            selected[stored - 1] -= (number & 3);
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_primes(const int *data, int n, int stride, int *selected, int selected_cap)
{
    if (!data || n <= 0 || stride <= 0) {
        return 0;
    }
    if (selected_cap < 0) {
        selected_cap = 0;
    }
    if (selected_cap > 0 && !selected) {
        return 0;
    }

    int stored = 0;
    int score = 0;
    for (int i = 0; i < n; ++i) {
        const int *ptr = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        int number = ptr[0];
        int is_prime = 1;

        if (number < 2) {
            is_prime = 0;
        } else if (number != 2 && number != 3) {
            if (((unsigned)number & 1u) == 0u) {
                is_prime = 0;
            } else if (number % 3 == 0) {
                is_prime = 0;
            } else {
                uint32_t un = (uint32_t)number;
                uint32_t limit = (uint32_t)__builtin_sqrt((double)un);
                while ((limit + 1u) * (limit + 1u) <= un) {
                    ++limit;
                }
                while (limit * limit > un) {
                    --limit;
                }

                uint32_t k = 1;
                while (1) {
                    uint32_t d1_first = 6u * k - 1u;
                    if (d1_first > limit) {
                        break;
                    }
                    uint32_t remaining = (limit - d1_first) / 6u + 1u;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, k, vl);
                    vuint32m1_t d1 = __riscv_vsub_vx_u32m1(__riscv_vmul_vx_u32m1(vk, 6u, vl), 1u, vl);
                    vuint32m1_t d2 = __riscv_vadd_vx_u32m1(d1, 2u, vl);

                    vuint32m1_t vn = __riscv_vmv_v_x_u32m1(un, vl);
                    vuint32m1_t r1 = __riscv_vremu_vv_u32m1(vn, d1, vl);
                    vuint32m1_t r2 = __riscv_vremu_vv_u32m1(vn, d2, vl);

                    vbool32_t z1 = __riscv_vmseq_vx_u32m1_b32(r1, 0u, vl);
                    vbool32_t z2 = __riscv_vmseq_vx_u32m1_b32(r2, 0u, vl);
                    vbool32_t d2_ok = __riscv_vmsleu_vx_u32m1_b32(d2, limit, vl);
                    z2 = __riscv_vmand_mm_b32(z2, d2_ok, vl);

                    vbool32_t any_div = __riscv_vmor_mm_b32(z1, z2, vl);
                    if (__riscv_vfirst_m_b32(any_div, vl) >= 0) {
                        is_prime = 0;
                        break;
                    }

                    k += (uint32_t)vl;
                }
            }
        }

        if (is_prime) {
            score += number;
            if (stored < selected_cap) {
                selected[stored] = number;
                ++stored;
            }
        } else if (stored > 0 && number > 0) {
            selected[stored - 1] -= (number & 3);
        }
    }

    return score;
}
