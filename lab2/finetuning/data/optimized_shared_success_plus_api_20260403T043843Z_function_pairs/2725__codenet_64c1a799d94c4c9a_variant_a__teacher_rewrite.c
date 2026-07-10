/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2725
 * Dataset record id: teacher::codenet_64c1a799d94c4c9a_variant_a::grounded_direct_v1
 * sample_id: codenet_64c1a799d94c4c9a_variant_a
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
int prune_stride_candidates(const int *signal, int n, int stride,
                            unsigned char *candidate, int *kept_idx,
                            long long *kept_prefix) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        candidate[i] = 1;
    }
    if (n > 0) candidate[0] = 0;
    if (n > 1) candidate[1] = 0;

    int kept_count = 0;
    long long running = 0;

    for (int i = 2; i < n; ++i) {
        if (!candidate[i]) {
            continue;
        }

        int anchor = signal[i * stride];
        if (anchor < 0) {
            candidate[i] = 0;
            continue;
        }

        kept_idx[kept_count] = i;
        running += (long long)anchor;
        kept_prefix[kept_count] = running;
        ++kept_count;

        for (int j = i + i; j < n; j += i) {
            int v = signal[j * stride];
            if (v <= anchor || (((j / i) & 1) == 0)) {
                candidate[j] = 0;
            }
        }
    }

    return kept_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_stride_candidates(const int *signal, int n, int stride, unsigned char *candidate, int *kept_idx, long long *kept_prefix)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(candidate + i, ones, vl);
        i += (int)vl;
    }
    if (n > 0) candidate[0] = 0;
    if (n > 1) candidate[1] = 0;

    int kept_count = 0;
    long long running = 0;

    for (int i = 2; i < n; ++i) {
        if (!candidate[i]) {
            continue;
        }

        int anchor = signal[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (anchor < 0) {
            candidate[i] = 0;
            continue;
        }

        kept_idx[kept_count] = i;
        running += (long long)anchor;
        kept_prefix[kept_count] = running;
        ++kept_count;

        int max_k = (n - 1) / i;
        int k = 2;
        ptrdiff_t sig_stride_bytes =
            (ptrdiff_t)i * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        while (k <= max_k) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(max_k - k + 1));
            const int *sig_base =
                signal + (ptrdiff_t)(k * i) * (ptrdiff_t)stride;
            vint32m4_t vv = __riscv_vlse32_v_i32m4(sig_base, sig_stride_bytes, vl);
            vbool8_t le = __riscv_vmsle_vx_i32m4_b8(vv, anchor, vl);

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vk = __riscv_vadd_vx_u32m4(vid, (uint32_t)k, vl);
            vuint32m4_t vk1 = __riscv_vand_vx_u32m4(vk, (uint32_t)1, vl);
            vbool8_t even = __riscv_vmseq_vx_u32m4_b8(vk1, (uint32_t)0, vl);

            vbool8_t kill = __riscv_vmor_mm_b8(le, even, vl);
            vuint32m4_t vj = __riscv_vmul_vx_u32m4(vk, (uint32_t)i, vl);

            vuint8m1_t zeros = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsoxei32_v_u8m1_m(kill, (uint8_t *)candidate, vj, zeros, vl);

            k += (int)vl;
        }
    }

    return kept_count;
}
