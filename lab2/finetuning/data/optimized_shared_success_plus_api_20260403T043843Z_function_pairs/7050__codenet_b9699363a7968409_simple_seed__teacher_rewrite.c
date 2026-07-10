/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7050
 * Dataset record id: teacher::codenet_b9699363a7968409_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9699363a7968409_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void fallitr(long long *restrict mp, long long h, long long width, long long x) {
    long long write = h - 1;
    for (long long i = h - 1; i >= 0; --i) {
        long long v = mp[i * width + x];
        if (v != -1) {
            mp[write * width + x] = v;
            --write;
        }
    }
    for (long long i = write; i >= 0; --i) {
        mp[i * width + x] = -1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fallitr(long long *restrict mp, long long h, long long width, long long x)
{
    long long write = h - 1;
    const ptrdiff_t stride = (ptrdiff_t)width * (ptrdiff_t)sizeof(int64_t);

    for (long long i = h - 1; i >= 0; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(i + 1));

        const int64_t *src = (const int64_t *)(mp + i * width + x);
        vint64m1_t v = __riscv_vlse64_v_i64m1(src, -stride, vl);
        vbool64_t m_keep = __riscv_vmsne_vx_i64m1_b64(v, (int64_t)-1, vl);
        size_t k = __riscv_vcpop_m_b64(m_keep, vl);

        if (k) {
            vint64m1_t packed = __riscv_vcompress_vm_i64m1(v, m_keep, vl);
            size_t vls = __riscv_vsetvl_e64m1(k);
            int64_t *dst = (int64_t *)(mp + write * width + x);
            __riscv_vsse64_v_i64m1(dst, -stride, packed, vls);
            write -= (long long)k;
        }

        i -= (long long)vl;
    }

    if (write >= 0) {
        for (long long r = 0; r <= write; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(write - r + 1));
            vint64m1_t vneg1 = __riscv_vmv_v_x_i64m1((int64_t)-1, vl);
            int64_t *dst = (int64_t *)(mp + r * width + x);
            __riscv_vsse64_v_i64m1(dst, stride, vneg1, vl);
            r += (long long)vl;
        }
    }
}
