/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3050
 * Dataset record id: teacher::codenet_71f34197cdfaa35e_variant_a::grounded_direct_v1
 * sample_id: codenet_71f34197cdfaa35e_variant_a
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
int sync_period_from_stride(const int *periods, int count, int stride, int upper_bound) {
    if (periods == 0 || count <= 0 || stride <= 0 || upper_bound <= 0) {
        return 0;
    }

    int idx = 0;
    int base = 0;
    while (idx < count) {
        int v = *(periods + idx * stride);
        if (v > base) {
            base = v;
        }
        idx++;
    }

    if (base <= 0) {
        return 0;
    }

    int candidate = base;
    while (candidate <= upper_bound) {
        int matched = 0;
        idx = 0;
        while (idx < count) {
            int v = *(periods + idx * stride);
            if (v > 0) {
                if (candidate % v != 0) {
                    break;
                }
                matched++;
            }
            idx++;
        }

        if (idx == count && matched > 0) {
            return candidate;
        }

        if (candidate > upper_bound - base) {
            break;
        }
        candidate += base;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sync_period_from_stride(const int *periods, int count, int stride, int upper_bound)
{
    if (periods == 0 || count <= 0 || stride <= 0 || upper_bound <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int base = 0;
    for (int idx = 0; idx < count; ++idx) {
        int v = periods[(ptrdiff_t)idx * (ptrdiff_t)stride];
        if (v > base) {
            base = v;
        }
    }

    if (base <= 0) {
        return 0;
    }

    int candidate = base;
    while (candidate <= upper_bound) {
        int matched = 0;
        int mismatch = 0;

        int idx = 0;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            const int *p = periods + (ptrdiff_t)idx * (ptrdiff_t)stride;

            vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            matched += (int)__riscv_vcpop_m_b32(mpos, vl);

            vint32m1_t vcan = __riscv_vmv_v_x_i32m1(candidate, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(mpos, vcan, v, vl);
            vbool32_t mmis = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
            mmis = __riscv_vmand_mm_b32(mmis, mpos, vl);
            if (__riscv_vcpop_m_b32(mmis, vl) != 0) {
                mismatch = 1;
                break;
            }

            idx += (int)vl;
        }

        if (!mismatch && idx == count && matched > 0) {
            return candidate;
        }

        if (candidate > upper_bound - base) {
            break;
        }
        candidate += base;
    }

    return 0;
}
