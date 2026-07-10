/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1733
 * Dataset record id: teacher::codenet_3e3c6f834e5156e7_variant_a::grounded_direct_v1
 * sample_id: codenet_3e3c6f834e5156e7_variant_a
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
long long scatter_reindex_stride(const int *values, int length, int stride,
                                 int old_capacity, int *keys_resized,
                                 unsigned char *occupied, int *visit_count)
{
    if (values == 0 || keys_resized == 0 || occupied == 0) {
        return -1;
    }
    if (length < 0 || stride <= 0 || old_capacity <= 0 || old_capacity > 1073741823) {
        return -1;
    }

    int new_capacity = old_capacity << 1;
    long long reduction = 0;

    for (int i = 0; i < new_capacity; ++i) {
        occupied[i] = 0;
        keys_resized[i] = 0;
        if (visit_count != 0) {
            visit_count[i] = 0;
        }
    }

    for (int i = 0; i < length; ++i) {
        int pending = values[i * stride];
        unsigned int h = (unsigned int)pending;
        h ^= h >> 16;
        h *= 2654435761u;
        int base = (int)(h % (unsigned int)new_capacity);
        int placed = 0;

        for (int probe = 0; probe < new_capacity; ++probe) {
            int pos = base + probe;
            if (pos >= new_capacity) {
                pos -= new_capacity;
            }

            if (visit_count != 0) {
                visit_count[pos] += 1;
            }

            if (!occupied[pos]) {
                occupied[pos] = 1;
                keys_resized[pos] = pending;
                reduction += (long long)pending * (long long)(probe + 1);
                placed = 1;
                break;
            }

            if ((probe & 1) == 1 && pending < keys_resized[pos]) {
                int tmp = keys_resized[pos];
                keys_resized[pos] = pending;
                pending = tmp;
            }
        }

        if (!placed) {
            reduction -= (long long)pending;
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long scatter_reindex_stride(const int *values, int length, int stride, int old_capacity, int *keys_resized, unsigned char *occupied, int *visit_count)
{
    if (values == 0 || keys_resized == 0 || occupied == 0) {
        return -1;
    }
    if (length < 0 || stride <= 0 || old_capacity <= 0 || old_capacity > 1073741823) {
        return -1;
    }

    int new_capacity = old_capacity << 1;
    long long reduction = 0;

    for (int i = 0; i < new_capacity;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(new_capacity - i));
        vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(occupied + i, z8, vl);
        i += (int)vl;
    }

    for (int i = 0; i < new_capacity;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(new_capacity - i));
        vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(keys_resized + i, z32, vl);
        i += (int)vl;
    }

    if (visit_count != 0) {
        for (int i = 0; i < new_capacity;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(new_capacity - i));
            vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(visit_count + i, z32, vl);
            i += (int)vl;
        }
    }

    const int *valp = values;
    for (int i = 0; i < length; ++i) {
        int pending = *valp;
        valp += stride;

        unsigned int h = (unsigned int)pending;
        h ^= h >> 16;
        h *= 2654435761u;
        int base = (int)(h % (unsigned int)new_capacity);
        int placed = 0;

        for (int probe = 0; probe < new_capacity; ++probe) {
            int pos = base + probe;
            if (pos >= new_capacity) {
                pos -= new_capacity;
            }

            if (visit_count != 0) {
                visit_count[pos] += 1;
            }

            if (!occupied[pos]) {
                occupied[pos] = 1;
                keys_resized[pos] = pending;
                reduction += (long long)pending * (long long)(probe + 1);
                placed = 1;
                break;
            }

            if ((probe & 1) == 1 && pending < keys_resized[pos]) {
                int tmp = keys_resized[pos];
                keys_resized[pos] = pending;
                pending = tmp;
            }
        }

        if (!placed) {
            reduction -= (long long)pending;
        }
    }

    return reduction;
}
