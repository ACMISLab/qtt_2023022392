/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4041
 * Dataset record id: teacher::codenet_9bb54e31f23fda31_variant_a::grounded_direct_v1
 * sample_id: codenet_9bb54e31f23fda31_variant_a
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
int build_compacted_product_digits(const int *factors, int factor_count,
                                   int *digits, int capacity,
                                   int stride, int *stride_sum)
{
    if (factors == 0 || digits == 0 || factor_count <= 0 || capacity <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < capacity; ++i) {
        digits[i] = 0;
    }
    digits[0] = 1;
    int used = 1;

    for (int i = 0; i < factor_count; ++i) {
        int factor = factors[i];
        if (factor < 0) {
            return -2;
        }

        long long carry = 0;
        for (int j = 0; j < used; ++j) {
            int old_digit = digits[j];
            long long v = (long long)old_digit * (long long)factor + carry;

            if (((i + j) % stride) == 0 && old_digit >= 5) {
                v += 1;
            }

            digits[j] = (int)(v % 10);
            carry = v / 10;
        }

        while (carry > 0) {
            if (used >= capacity) {
                return -3;
            }
            digits[used] = (int)(carry % 10);
            carry /= 10;
            ++used;
        }

        while (used > 1 && digits[used - 1] == 0) {
            --used;
        }
    }

    for (int left = 0, right = used - 1; left < right; ++left, --right) {
        int t = digits[left];
        digits[left] = digits[right];
        digits[right] = t;
    }

    if (stride_sum != 0) {
        int sum = 0;
        for (int i = 0; i < used; i += stride) {
            sum += digits[i];
        }
        *stride_sum = sum;
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_compacted_product_digits(const int *factors, int factor_count, int *digits, int capacity, int stride, int *stride_sum)
{
    if (factors == 0 || digits == 0 || factor_count <= 0 || capacity <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < capacity;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(capacity - i));
        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(digits + i), vzero, vl);
        i += (int)vl;
    }

    digits[0] = 1;
    int used = 1;

    for (int i = 0; i < factor_count; ++i) {
        int factor = factors[i];
        if (factor < 0) {
            return -2;
        }

        long long carry = 0;
        int next_bump = 0;
        if (stride != 1) {
            int mod = i % stride;
            next_bump = (mod == 0) ? 0 : (stride - mod);
        }
        for (int j = 0; j < used; ++j) {
            int old_digit = digits[j];
            long long v = (long long)old_digit * (long long)factor + carry;

            if (j == next_bump) {
                if (old_digit >= 5) {
                    v += 1;
                }
                next_bump += stride;
            }

            digits[j] = (int)(v % 10);
            carry = v / 10;
        }

        while (carry > 0) {
            if (used >= capacity) {
                return -3;
            }
            digits[used] = (int)(carry % 10);
            carry /= 10;
            ++used;
        }

        while (used > 1 && digits[used - 1] == 0) {
            --used;
        }
    }

    for (int left = 0, right = used - 1; left < right; ++left, --right) {
        int t = digits[left];
        digits[left] = digits[right];
        digits[right] = t;
    }

    if (stride_sum != 0) {
        long long sum = 0;
        long long tail_sum = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

        int base = 0;
        while (base < used) {
            size_t remaining = (size_t)((used - base + stride - 1) / stride);
            if (remaining >= vlmax) {
                vint32m4_t v = __riscv_vlse32_v_i32m4((const int32_t *)(digits + base), byte_stride, vlmax);
                vacc = __riscv_vadd_vv_i32m4(vacc, v, vlmax);
                base += (int)(vlmax * (size_t)stride);
            } else {
                for (int idx = base; idx < used; idx += stride) {
                    tail_sum += (long long)digits[idx];
                }
                break;
            }
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vinit, vlmax);
        sum = (long long)__riscv_vmv_x_s_i32m1_i32(vred) + tail_sum;
        *stride_sum = (int)sum;
    }

    return used;
}
