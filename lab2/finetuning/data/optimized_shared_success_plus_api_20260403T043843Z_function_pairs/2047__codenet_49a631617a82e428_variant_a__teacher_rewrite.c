/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2047
 * Dataset record id: teacher::codenet_49a631617a82e428_variant_a::grounded_direct_v1
 * sample_id: codenet_49a631617a82e428_variant_a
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
int reduce_rare_byte_energy(const unsigned char *data, int length, int step)
{
    int freq[256] = {0};
    int i;
    int energy = 0;

    if (data == 0 || length <= 0)
        return 0;
    if (step <= 0)
        step = 1;

    for (i = 0; i < length; i += step)
    {
        unsigned char v = *(data + i);
        freq[v] += 1;
    }

    for (i = 0; i < length; i += step)
    {
        unsigned char v = *(data + i);
        if (freq[v] == 1)
            energy += (int)v;
        else if (freq[v] > 3)
            energy -= freq[v] - 3;
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_rare_byte_energy(const unsigned char *data, int length, int step)
{
    int freq[256] = {0};
    int i;

    if (data == 0 || length <= 0)
        return 0;
    if (step <= 0)
        step = 1;

    for (i = 0; i < length; i += step) {
        unsigned int v = data[i];
        freq[v] += 1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    ptrdiff_t bstride = (ptrdiff_t)step;
    for (i = 0; i < length; ) {
        int remaining = ((length - 1 - i) / step) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vuint8mf4_t vb = __riscv_vlse8_v_u8mf4(data + i, bstride, vl);
        vuint16mf2_t v_u16 = __riscv_vwmulu_vx_u16mf2(vb, 1, vl);
        vuint16mf2_t idx16 = __riscv_vwmulu_vx_u16mf2(vb, 4, vl);

        vuint32m1_t idx = __riscv_vwaddu_vx_u32m1(idx16, 0, vl);
        vint32m1_t vfreq = __riscv_vluxei32_v_i32m1((const int32_t *)freq, idx, vl);

        vuint32m1_t v_u32 = __riscv_vwaddu_vx_u32m1(v_u16, 0, vl);
        vint32m1_t vbyte = __riscv_vreinterpret_v_u32m1_i32m1(v_u32);

        vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(vfreq, 1, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_eq1, vacc, vbyte, vl);

        vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vfreq, 3, vl);
        vint32m1_t vthree = __riscv_vmv_v_x_i32m1(3, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vthree, vfreq, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_gt3, vacc, vdelta, vl);

        i += step * (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
