/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4346
 * Dataset record id: teacher::codenet_a6e3b01f184a9672_variant_a::grounded_direct_v1
 * sample_id: codenet_a6e3b01f184a9672_variant_a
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
int stride_prime_bucket_sum(const int *src, int n, int stride, int cutoff, int *bucket) {
    if (bucket == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        bucket[i] = 1;
    }
    bucket[0] = 0;
    if (n > 1) {
        bucket[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (bucket[p] != 0) {
            for (int j = p * p; j < n; j += p) {
                bucket[j] = 0;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        int v = src ? src[i] : i;
        if (bucket[i] != 0 && v >= cutoff) {
            bucket[i] = 2;
            total += v;
        } else if (bucket[i] == 0 && v > cutoff) {
            bucket[i] = -1;
            total += v / 4;
        } else {
            bucket[i] = 0;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_bucket_sum(const int *src, int n, int stride, int cutoff, int *bucket)
{
    if (bucket == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(bucket + i, vone, vl);
        i += (int)vl;
    }
    bucket[0] = 0;
    if (n > 1) {
        bucket[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (bucket[p] != 0) {
            for (int j = p * p; j < n; j += p) {
                bucket[j] = 0;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vlmax);

    vint32m1_t vsum = vzero;
    for (int t = 0; t < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

        ptrdiff_t base = (ptrdiff_t)t * (ptrdiff_t)stride;
        vint32m1_t vb = __riscv_vlse32_v_i32m1(bucket + base, byte_stride, vl);

        vint32m1_t vv;
        if (src != 0) {
            vv = __riscv_vlse32_v_i32m1(src + base, byte_stride, vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vt = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vuint32m1_t vi = __riscv_vmul_vx_u32m1(vt, (uint32_t)stride, vl);
            vv = __riscv_vreinterpret_v_u32m1_i32m1(vi);
        }

        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vv, cutoff, vl);
        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vv, cutoff, vl);

        vint32m1_t ge_flag = __riscv_vmerge_vvm_i32m1(vzero, vone, mge, vl);
        vint32m1_t gt_flag = __riscv_vmerge_vvm_i32m1(vzero, vone, mgt, vl);

        vint32m1_t prime_ok = __riscv_vmul_vv_i32m1(ge_flag, vb, vl);
        vint32m1_t notprime = __riscv_vsub_vv_i32m1(vone, vb, vl);
        vint32m1_t comp_ok = __riscv_vmul_vv_i32m1(gt_flag, notprime, vl);

        vint32m1_t bout = __riscv_vmul_vv_i32m1(prime_ok, vtwo, vl);
        bout = __riscv_vsub_vv_i32m1(bout, comp_ok, vl);
        __riscv_vsse32_v_i32m1(bucket + base, byte_stride, bout, vl);

        vint32m1_t vprime = __riscv_vmul_vv_i32m1(vv, prime_ok, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vl);
        vint32m1_t adj = __riscv_vand_vx_i32m1(sign, 3, vl);
        vint32m1_t vadj = __riscv_vadd_vv_i32m1(vv, adj, vl);
        vint32m1_t vdiv4 = __riscv_vsra_vx_i32m1(vadj, 2, vl);
        vint32m1_t vcomp = __riscv_vmul_vv_i32m1(vdiv4, comp_ok, vl);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vprime, vcomp, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        t += (int)vl;
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
