/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1590
 * Dataset record id: teacher::codenet_38bb93f0f52c8484_variant_a::grounded_direct_v1
 * sample_id: codenet_38bb93f0f52c8484_variant_a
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
long long update_stride_digit_buckets(const int *arr, int n, int stride, int cutoff, long long *buckets, int bucket_count)
{
    int idx = 0;
    long long total = 0;

    while (idx < n) {
        int v = arr[idx * stride];
        unsigned int u;

        if (v < 0) {
            u = (unsigned int)(-(v + 1)) + 1u;
        } else {
            u = (unsigned int)v;
        }

        int digits = 1;
        while (u >= 10u) {
            u /= 10u;
            digits++;
        }

        if (digits < bucket_count) {
            if (v >= cutoff) {
                buckets[digits] += (long long)v;
                total += (long long)v;
            } else {
                long long delta = (long long)cutoff - (long long)v;
                buckets[digits] -= delta;
                total -= delta;
            }
        } else {
            total += (v & 1) ? digits : -digits;
        }

        idx++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long update_stride_digit_buckets(const int *arr, int n, int stride, int cutoff, long long *buckets, int bucket_count)
{
    if (n <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int dmax = bucket_count - 1;
    if (dmax > 10) dmax = 10;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t acc_total = __riscv_vmv_v_x_i64m1(0, vlmax);

    vint64m1_t acc_b1 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b2 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b3 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b4 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b5 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b6 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b7 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b8 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b9 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t acc_b10 = __riscv_vmv_v_x_i64m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));

        vint32mf2_t v32 = __riscv_vlse32_v_i32mf2((const int32_t *)(arr + idx * stride), byte_stride, vl);
        vint64m1_t v = __riscv_vsext_vf2_i64m1(v32, vl);

        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(v, (int64_t)0, vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(v, vl);
        vint64m1_t av = __riscv_vmerge_vvm_i64m1(v, vneg, mneg, vl);

        vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t digits = __riscv_vmv_v_x_i64m1(1, vl);

        vbool64_t m;
        vint64m1_t inc;

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)10, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)100, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)1000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)10000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)100000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)1000000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)10000000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)100000000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        m = __riscv_vmsge_vx_i64m1_b64(av, (int64_t)1000000000, vl);
        inc = __riscv_vmerge_vxm_i64m1(zeros, (int64_t)1, m, vl);
        digits = __riscv_vadd_vv_i64m1(digits, inc, vl);

        vbool64_t in_bucket = __riscv_vmslt_vx_i64m1_b64(digits, (int64_t)bucket_count, vl);

        vint64m1_t v_minus_cutoff = __riscv_vadd_vx_i64m1(v, -(int64_t)cutoff, vl);
        vbool64_t ge_cut = __riscv_vmsge_vx_i64m1_b64(v, (int64_t)cutoff, vl);
        vint64m1_t bucket_contrib = __riscv_vmerge_vvm_i64m1(v_minus_cutoff, v, ge_cut, vl);

        vint64m1_t parity = __riscv_vand_vx_i64m1(v, (int64_t)1, vl);
        vbool64_t odd = __riscv_vmsne_vx_i64m1_b64(parity, (int64_t)0, vl);
        vint64m1_t neg_digits = __riscv_vneg_v_i64m1(digits, vl);
        vint64m1_t else_contrib = __riscv_vmerge_vvm_i64m1(neg_digits, digits, odd, vl);

        vint64m1_t contrib = __riscv_vmerge_vvm_i64m1(else_contrib, bucket_contrib, in_bucket, vl);
        acc_total = __riscv_vadd_vv_i64m1(acc_total, contrib, vl);

        if (dmax >= 1) {
            vbool64_t md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)1, vl);
            vint64m1_t masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
            acc_b1 = __riscv_vadd_vv_i64m1(acc_b1, masked, vl);
            if (dmax >= 2) {
                md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)2, vl);
                masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                acc_b2 = __riscv_vadd_vv_i64m1(acc_b2, masked, vl);
                if (dmax >= 3) {
                    md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)3, vl);
                    masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                    acc_b3 = __riscv_vadd_vv_i64m1(acc_b3, masked, vl);
                    if (dmax >= 4) {
                        md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)4, vl);
                        masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                        acc_b4 = __riscv_vadd_vv_i64m1(acc_b4, masked, vl);
                        if (dmax >= 5) {
                            md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)5, vl);
                            masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                            acc_b5 = __riscv_vadd_vv_i64m1(acc_b5, masked, vl);
                            if (dmax >= 6) {
                                md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)6, vl);
                                masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                                acc_b6 = __riscv_vadd_vv_i64m1(acc_b6, masked, vl);
                                if (dmax >= 7) {
                                    md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)7, vl);
                                    masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                                    acc_b7 = __riscv_vadd_vv_i64m1(acc_b7, masked, vl);
                                    if (dmax >= 8) {
                                        md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)8, vl);
                                        masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                                        acc_b8 = __riscv_vadd_vv_i64m1(acc_b8, masked, vl);
                                        if (dmax >= 9) {
                                            md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)9, vl);
                                            masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                                            acc_b9 = __riscv_vadd_vv_i64m1(acc_b9, masked, vl);
                                            if (dmax >= 10) {
                                                md = __riscv_vmseq_vx_i64m1_b64(digits, (int64_t)10, vl);
                                                masked = __riscv_vmerge_vvm_i64m1(zeros, bucket_contrib, md, vl);
                                                acc_b10 = __riscv_vadd_vv_i64m1(acc_b10, masked, vl);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        idx += (int)vl;
    }

    vint64m1_t zreduce = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t total_vec = __riscv_vredsum_vs_i64m1_i64m1(acc_total, zreduce, vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(total_vec);

    if (dmax >= 1) {
        buckets[1] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b1, zreduce, vlmax));
        if (dmax >= 2) {
            buckets[2] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b2, zreduce, vlmax));
            if (dmax >= 3) {
                buckets[3] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b3, zreduce, vlmax));
                if (dmax >= 4) {
                    buckets[4] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b4, zreduce, vlmax));
                    if (dmax >= 5) {
                        buckets[5] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b5, zreduce, vlmax));
                        if (dmax >= 6) {
                            buckets[6] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b6, zreduce, vlmax));
                            if (dmax >= 7) {
                                buckets[7] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b7, zreduce, vlmax));
                                if (dmax >= 8) {
                                    buckets[8] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b8, zreduce, vlmax));
                                    if (dmax >= 9) {
                                        buckets[9] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b9, zreduce, vlmax));
                                        if (dmax >= 10) {
                                            buckets[10] += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(acc_b10, zreduce, vlmax));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return total;
}
