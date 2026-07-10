/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4023
 * Dataset record id: teacher::codenet_9b05a45df6ab1e88_variant_a::grounded_direct_v1
 * sample_id: codenet_9b05a45df6ab1e88_variant_a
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
int check_and_reduce_strided(const int *data, int n, int stride, int *violations, long long *positive_sum) {
    if (data == 0 || violations == 0 || positive_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int bad = 0;
    long long sum = 0;
    int prev = *(data + 0);

    for (int i = 0; i < n; ++i) {
        int cur = *(data + i * stride);
        if (i > 0 && cur < prev) {
            bad++;
        }
        if (cur > 0) {
            sum += (long long)cur;
        }
        prev = cur;
    }

    *violations = bad;
    *positive_sum = sum;
    return bad == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_and_reduce_strided(const int *data, int n, int stride, int *violations, long long *positive_sum)
{
    if (data == 0 || violations == 0 || positive_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int bad = 0;
    long long sum = 0;
    int prev = data[0];
    if (prev > 0) {
        sum += (long long)prev;
    }
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc_bad = vzero32;
    vint64m2_t vacc_sum = __riscv_vmv_v_x_i64m2(0, vl);

    for (int i = 1; i < n; i += (int)vl) {
        int rem = n - i;
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vl);

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
        vbool32_t vlt = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
        vlt = __riscv_vmand_mm_b32(vlt, active, vl);
        vint32m1_t vbad = __riscv_vmerge_vvm_i32m1(vzero32, vone32, vlt, vl);
        vacc_bad = __riscv_vadd_vv_i32m1(vacc_bad, vbad, vl);

        vbool32_t vposm = __riscv_vmsgt_vx_i32m1_b32(vcur, 0, vl);
        vposm = __riscv_vmand_mm_b32(vposm, active, vl);
        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero32, vcur, vposm, vl);
        vint64m2_t vpos_w = __riscv_vwadd_vv_i64m2(vpos, vzero32, vl);
        vacc_sum = __riscv_vadd_vv_i64m2(vacc_sum, vpos_w, vl);

        size_t last = rem < (int)vl ? (size_t)rem - 1 : vl - 1;
        vint32m1_t vlast_vec = __riscv_vslidedown_vx_i32m1(vcur, last, vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vlast_vec);
    }

    vint32m1_t vbad_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_bad, vzero32, vl);
    bad += __riscv_vmv_x_s_i32m1_i32(vbad_sum);

    vint64m1_t vsum64 = __riscv_vredsum_vs_i64m2_i64m1(vacc_sum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    sum += (long long)__riscv_vmv_x_s_i64m1_i64(vsum64);

    *violations = bad;
    *positive_sum = sum;
    return bad == 0;
}
