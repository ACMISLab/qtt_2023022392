/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6479
 * Dataset record id: teacher::codenet_17418e72601a1e49_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17418e72601a1e49_variant_a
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
int score_strided_match(const int *a, const int *b, int n, int stride, int out[3]) {
    if (!a || !b || !out || n <= 0 || stride <= 0) {
        return -1;
    }

    int hit = 0;
    int shifted = 0;
    int miss = 0;

    out[0] = 0;
    out[1] = 0;
    out[2] = 0;

    for (int i = 0; i < n; ++i) {
        int v = b[i];
        if (v == a[i]) {
            hit++;
            continue;
        }

        int found = 0;
        for (int step = 1; step < n; ++step) {
            int j = i + step * stride;
            while (j >= n) {
                j -= n;
            }
            if (a[j] == v) {
                found = 1;
                break;
            }
        }

        if (found) {
            shifted++;
        } else {
            miss++;
            if (i > 0 && b[i - 1] == a[i]) {
                miss++;
            }
        }
    }

    out[0] = hit;
    out[1] = shifted;
    out[2] = miss;
    return hit * 3 + shifted - miss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_match(const int *a, const int *b, int n, int stride, int out[3])
{
    if (!a || !b || !out || n <= 0 || stride <= 0) {
        return -1;
    }

    int hit = 0;
    int shifted = 0;
    int miss = 0;

    if (n == 1) {
        int v = b[0];
        if (v == a[0]) {
            hit = 1;
        } else {
            miss = 1;
        }
        out[0] = hit;
        out[1] = shifted;
        out[2] = miss;
        return hit * 3 + shifted - miss;
    }

    {
        int v = b[0];
        if (v == a[0]) {
            hit++;
        } else {
            int found = 0;
            for (int step = 1; step < n; ++step) {
                int j = step * stride;
                while (j >= n) {
                    j -= n;
                }
                if (a[j] == v) {
                    found = 1;
                    break;
                }
            }
            if (found) {
                shifted++;
            } else {
                miss++;
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t acc_hit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t acc_shifted = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t acc_miss = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t ivec = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vint32m1_t avec = __riscv_vle32_v_i32m1(a + i, vl);
        vint32m1_t bvec = __riscv_vle32_v_i32m1(b + i, vl);

        vbool32_t hit_m = __riscv_vmseq_vv_i32m1_b32(avec, bvec, vl);
        vbool32_t need_m = __riscv_vmnot_m_b32(hit_m, vl);
        vbool32_t found_m = __riscv_vmclr_m_b32(vl);

        for (int step = 1; step < n; ++step) {
            int t = (int)(((long long)step * (long long)stride) % (long long)n);
            if (t == 0) {
                continue;
            }

            vuint32m1_t jvec = __riscv_vadd_vx_u32m1(ivec, (uint32_t)t, vl);
            vbool32_t ge_m = __riscv_vmsgeu_vx_u32m1_b32(jvec, (uint32_t)n, vl);
            jvec = __riscv_vsub_vx_u32m1_m(ge_m, jvec, (uint32_t)n, vl);

            vuint32m1_t offs = __riscv_vmul_vx_u32m1(jvec, 4u, vl);
            vint32m1_t ag = __riscv_vloxei32_v_i32m1(a, offs, vl);

            vbool32_t eq_m = __riscv_vmseq_vv_i32m1_b32(ag, bvec, vl);
            eq_m = __riscv_vmand_mm_b32(eq_m, need_m, vl);

            found_m = __riscv_vmor_mm_b32(found_m, eq_m, vl);
            need_m = __riscv_vmandn_mm_b32(need_m, found_m, vl);
        }

        vbool32_t shifted_m = found_m;
        vbool32_t miss_m = need_m;

        vint32m1_t prevb = __riscv_vle32_v_i32m1(b + i - 1, vl);
        vbool32_t extra_m = __riscv_vmseq_vv_i32m1_b32(prevb, avec, vl);
        extra_m = __riscv_vmand_mm_b32(extra_m, miss_m, vl);

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t hit_add = __riscv_vmerge_vxm_i32m1(z, 1, hit_m, vl);
        vint32m1_t shifted_add = __riscv_vmerge_vxm_i32m1(z, 1, shifted_m, vl);
        vint32m1_t miss_add = __riscv_vmerge_vxm_i32m1(z, 1, miss_m, vl);
        vint32m1_t extra_add = __riscv_vmerge_vxm_i32m1(z, 1, extra_m, vl);
        miss_add = __riscv_vadd_vv_i32m1(miss_add, extra_add, vl);

        acc_hit = __riscv_vadd_vv_i32m1(acc_hit, hit_add, vl);
        acc_shifted = __riscv_vadd_vv_i32m1(acc_shifted, shifted_add, vl);
        acc_miss = __riscv_vadd_vv_i32m1(acc_miss, miss_add, vl);

        i += (int)vl;
    }

    {
        size_t vl = vlmax;
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t r0 = __riscv_vredsum_vs_i32m1_i32m1(acc_hit, zero, vl);
        vint32m1_t r1 = __riscv_vredsum_vs_i32m1_i32m1(acc_shifted, zero, vl);
        vint32m1_t r2 = __riscv_vredsum_vs_i32m1_i32m1(acc_miss, zero, vl);

        hit += __riscv_vmv_x_s_i32m1_i32(r0);
        shifted += __riscv_vmv_x_s_i32m1_i32(r1);
        miss += __riscv_vmv_x_s_i32m1_i32(r2);
    }

    out[0] = hit;
    out[1] = shifted;
    out[2] = miss;
    return hit * 3 + shifted - miss;
}
