/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7101
 * Dataset record id: teacher::codenet_cecbb9e3cefc6291_variant_a::grounded_direct_v1
 * sample_id: codenet_cecbb9e3cefc6291_variant_a
 * split: val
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
int collect_first_hits_strided(const int *data, int n, int stride,
                               int *visited, int visited_len,
                               int threshold, long long *sum_out) {
    if (data == 0 || visited == 0 || sum_out == 0 || n <= 0 || stride <= 0 || visited_len <= 0) {
        return 0;
    }

    for (int i = 0; i < visited_len; ++i) {
        visited[i] = 0;
    }

    long long sum = 0;
    int hits = 0;

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = data[idx];
        int key = v % visited_len;
        if (key < 0) {
            key += visited_len;
        }

        if (visited[key] == 0) {
            visited[key] = 1;
            if (v >= threshold) {
                sum += (long long)v;
                ++hits;
            }
        } else if (v < threshold) {
            sum -= (long long)(threshold - v);
        }
    }

    *sum_out = sum;
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_first_hits_strided(const int *data, int n, int stride, int *visited, int visited_len, int threshold, long long *sum_out)
{
    if (data == 0 || visited == 0 || sum_out == 0 || n <= 0 || stride <= 0 || visited_len <= 0) {
        return 0;
    }

    for (int i = 0; i < visited_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(visited_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(visited + i), vzero, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vl = __riscv_vsetvl_e32m1(8);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vl);
    vint32m1_t vhit_acc = vzero32;

    int i = 0;
    const int vec_end = n - (n % (int)vl);
    for (; i < vec_end; i += (int)vl) {
        const vint32m1_t vv = __riscv_vlse32_v_i32m1(
            (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride),
            byte_stride,
            vl);

        vint32m1_t vkey = __riscv_vrem_vx_i32m1(vv, visited_len, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vkey, 0, vl);
        vint32m1_t vkey_add = __riscv_vadd_vx_i32m1(vkey, visited_len, vl);
        vkey = __riscv_vmerge_vvm_i32m1(vkey, vkey_add, mneg, vl);

        vuint32m1_t vkey_u = __riscv_vreinterpret_v_i32m1_u32m1(vkey);
        vuint32m1_t voffs = __riscv_vmul_vx_u32m1(vkey_u, (uint32_t)sizeof(int32_t), vl);
        vint32m1_t vvis = __riscv_vloxei32_v_i32m1((const int32_t *)visited, voffs, vl);
        vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

        vbool32_t dup = __riscv_vmnot_m_b32(__riscv_vmseq_vv_i32m1_b32(vkey, vkey, vl), vl);
        for (size_t s = 1; s < vl; ++s) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero32, vkey, s, vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vkey, vshift, vl);
            vbool32_t mge = __riscv_vmsgeu_vx_u32m1_b32(vid, s, vl);
            meq = __riscv_vmand_mm_b32(meq, mge, vl);
            dup = __riscv_vmor_mm_b32(dup, meq, vl);
        }

        vbool32_t mfirst = __riscv_vmand_mm_b32(munvis, __riscv_vmnot_m_b32(dup, vl), vl);
        __riscv_vsoxei32_v_i32m1_m(mfirst, (int32_t *)visited, voffs, vone32, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vv, threshold, vl);
        vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(mfirst, mge, vl);
        vbool32_t mnotfirst = __riscv_vmnot_m_b32(mfirst, vl);
        vbool32_t msub = __riscv_vmand_mm_b32(mnotfirst, mlt, vl);

        vint32m1_t vdelta = vzero32;
        vdelta = __riscv_vmerge_vvm_i32m1(vdelta, vv, mhit, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vv, threshold, vl);
        vdelta = __riscv_vmerge_vvm_i32m1(vdelta, vsub, msub, vl);

        vint64m2_t vdelta64 = __riscv_vwadd_vx_i64m2(vdelta, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vdelta64, vl);

        vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero32, vone32, mhit, vl);
        vhit_acc = __riscv_vadd_vv_i32m1(vhit_acc, vhit, vl);
    }

    long long sum = 0;
    int hits = 0;
    {
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vl);
        int64_t part = 0;
        __riscv_vse64_v_i64m1(&part, vred, 1);
        sum = (long long)part;
    }
    {
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, vzero32, vl);
        int32_t part = 0;
        __riscv_vse32_v_i32m1(&part, vred, 1);
        hits = (int)part;
    }

    for (; i < n; ++i) {
        int idx = i * stride;
        int v = data[idx];
        int key = v % visited_len;
        if (key < 0) {
            key += visited_len;
        }

        if (visited[key] == 0) {
            visited[key] = 1;
            if (v >= threshold) {
                sum += (long long)v;
                ++hits;
            }
        } else if (v < threshold) {
            sum -= (long long)(threshold - v);
        }
    }

    *sum_out = sum;
    return hits;
}
