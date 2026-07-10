/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4696
 * Dataset record id: teacher::codenet_b603ca8142fef26d_variant_a::grounded_direct_v1
 * sample_id: codenet_b603ca8142fef26d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int append_clipped_strided_sum(int *buffer, int capacity, int sentinel,
                               const int *src, int n, int stride, int threshold)
{
    if (capacity <= 0 || n < 0 || stride <= 0) {
        return 0;
    }

    int *tail = buffer;
    int used = 0;
    while (used < capacity && *tail != sentinel) {
        tail += 1;
        used += 1;
    }

    int i = 0;
    while (i < n && used < capacity - 1) {
        int v = src[i * stride];
        if (v > threshold) {
            *tail = v - threshold;
            tail += 1;
            used += 1;
        }
        i += 1;
    }

    if (used < capacity) {
        buffer[used] = sentinel;
    }

    int sum = 0;
    int k = 0;
    while (k < used) {
        sum += buffer[k];
        k += 1;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_clipped_strided_sum(int *buffer, int capacity, int sentinel,
                               const int *src, int n, int stride,
                               int threshold)
{
    if (capacity <= 0 || n < 0 || stride <= 0) {
        return 0;
    }

    int *tail = buffer;
    int used = 0;
    while (used < capacity && *tail != sentinel) {
        tail += 1;
        used += 1;
    }

    if (n > 0 && used < capacity - 1) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int remaining = (capacity - 1) - used;

        int i = 0;
        while (i < n && remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(
                src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

            vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
            size_t count = __riscv_vcpop_m_b32(mask, vl);
            if (count != 0) {
                vint32m1_t vsub = __riscv_vsub_vx_i32m1(vs, threshold, vl);
                vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vsub, mask, vl);

                size_t to_store = count;
                if (to_store > (size_t)remaining) {
                    to_store = (size_t)remaining;
                }

                __riscv_vse32_v_i32m1(tail, vpack, to_store);
                tail += (ptrdiff_t)to_store;
                used += (int)to_store;
                remaining -= (int)to_store;
                if (to_store != count) {
                    break;
                }
            }

            i += (int)vl;
        }
    }

    if (used < capacity) {
        buffer[used] = sentinel;
    }

    int sum = 0;
    if (used > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int k = 0;
        while (k < used) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(used - k));
            vint32m1_t vb = __riscv_vle32_v_i32m1(buffer + k, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vb, vl);
            k += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return sum;
}
