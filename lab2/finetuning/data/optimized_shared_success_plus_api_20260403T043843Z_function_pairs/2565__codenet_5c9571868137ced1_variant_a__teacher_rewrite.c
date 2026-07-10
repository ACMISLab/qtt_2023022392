/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2565
 * Dataset record id: teacher::codenet_5c9571868137ced1_variant_a::grounded_direct_v1
 * sample_id: codenet_5c9571868137ced1_variant_a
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
unsigned compact_threshold_with_penalty(int *values, unsigned n, int threshold, int penalty, long long *reduction)
{
    if (values == 0 || reduction == 0) {
        return 0;
    }

    unsigned write = 0;
    long long acc = 0;

    for (unsigned read = 0; read < n; ++read) {
        int cur = *(values + read);
        if (cur >= threshold) {
            int adjusted = cur - (int)(read - write);
            *(values + write) = adjusted;
            acc += (long long)adjusted;
            ++write;
        } else {
            acc -= (long long)(threshold - cur + penalty);
        }
    }

    for (unsigned i = write; i < n; ++i) {
        values[i] = 0;
    }

    *reduction = acc;
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int compact_threshold_with_penalty(int *values, unsigned n, int threshold, int penalty, long long *reduction)
{
    if (values == 0 || reduction == 0) {
        return 0;
    }

    unsigned write = 0;
    if (n == 0) {
        *reduction = 0;
        return 0;
    }

    unsigned read = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vwadd_vv_i64m2(z32, z32, vlmax);

    while (read < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - read));
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(values + read), vl);

        vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(vcur, threshold, vl);
        size_t keep = __riscv_vcpop_m_b32(mkeep, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vread = __riscv_vadd_vx_u32m1(vid, (uint32_t)read, vl);
        vuint32m1_t vrank = __riscv_viota_m_u32m1(mkeep, vl);
        vuint32m1_t vwrite = __riscv_vadd_vx_u32m1(vrank, (uint32_t)write, vl);
        vuint32m1_t vdelta_u = __riscv_vsub_vv_u32m1(vread, vwrite, vl);
        vint32m1_t vdelta = __riscv_vreinterpret_v_u32m1_i32m1(vdelta_u);

        int thrpen = threshold + penalty;
        vbool32_t mdiscard = __riscv_vmnot_m_b32(mkeep, vl);
        vint32m1_t vsub = __riscv_vmerge_vxm_i32m1(vdelta, thrpen, mdiscard, vl);
        vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vcur, vsub, vl);
        vacc = __riscv_vwadd_wv_i64m2(vacc, vcontrib, vl);

        if (keep) {
            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vcontrib, mkeep, vl);
            size_t vlw = __riscv_vsetvl_e32m1(keep);
            __riscv_vse32_v_i32m1((int32_t *)(values + write), vpack, vlw);
            write += (unsigned)keep;
        }

        read += (unsigned)vl;
    }

    size_t vl64 = __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vl64);
    size_t one = __riscv_vsetvl_e64m1(1);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred, one);
    long long acc = (long long)sum_buf[0];

    unsigned i = write;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(values + i), vzero, vl);
        i += (unsigned)vl;
    }

    *reduction = acc;
    return write;
}
