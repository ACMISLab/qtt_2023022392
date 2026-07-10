/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4922
 * Dataset record id: teacher::codenet_c09860f84329929a_variant_a::grounded_direct_v1
 * sample_id: codenet_c09860f84329929a_variant_a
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
int stride_unique_prefix(const int *x, int n, int stride, int *prefix) {
    if (!x || !prefix || n <= 0 || stride <= 0) {
        return 0;
    }

    int running = 0;
    int out_idx = 0;

    for (int i = 0; i < n; i += stride) {
        int seen = 0;
        for (int j = i - stride; j >= 0; j -= stride) {
            if (*(x + j) == *(x + i)) {
                seen = 1;
                break;
            }
        }

        if (seen) {
            running -= *(x + i);
        } else {
            running += *(x + i);
        }
        prefix[out_idx++] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_unique_prefix(const int *x, int n, int stride, int *prefix)
{
    if (!x || !prefix || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    int gathered[count];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(x + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(gathered + i, vs, vl);
        i += (int)vl;
    }

    int running = 0;
    int out_idx = 0;

    for (int i = 0; i < count; ++i) {
        int seen = 0;
        int val = gathered[i];
        for (int j = 0; j < i; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j));
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(gathered + j), vl);
            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vprev, val, vl);
            if (__riscv_vfirst_m_b32(eq, vl) >= 0) {
                seen = 1;
                break;
            }
            j += (int)vl;
        }

        if (seen) {
            running -= val;
        } else {
            running += val;
        }
        prefix[out_idx++] = running;
    }

    return running;
}
