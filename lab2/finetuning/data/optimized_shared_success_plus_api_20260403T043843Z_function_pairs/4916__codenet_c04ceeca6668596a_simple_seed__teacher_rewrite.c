/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4916
 * Dataset record id: teacher::codenet_c04ceeca6668596a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c04ceeca6668596a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1(double *restrict out, const unsigned char *restrict src, int n)
{
    for (int i = 0; i < n; ++i) {
        const int base = i * 10;

        double x = 0.0;
        x = x * 10.0 + (double)(src[base + 1] ^ 48);
        x = x * 10.0 + (double)(src[base + 2] ^ 48);
        x = x * 10.0 + (double)(src[base + 3] ^ 48);
        x = x * 10.0 + (double)(src[base + 4] ^ 48);

        double p = 0.1;
        x = x + (double)(src[base + 6] ^ 48) * p; p *= 0.1;
        x = x + (double)(src[base + 7] ^ 48) * p; p *= 0.1;
        x = x + (double)(src[base + 8] ^ 48) * p; p *= 0.1;
        x = x + (double)(src[base + 9] ^ 48) * p;

        out[i] = (src[base + 0] == (unsigned char)'-') ? -x : x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(double *restrict out, const unsigned char *restrict src, int n)
{
    const ptrdiff_t stride = 10;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        const unsigned char *p = src + (size_t)i * 10;

        vuint8mf8_t s0 = __riscv_vlse8_v_u8mf8(p + 0, stride, vl);
        vbool64_t neg_mask = __riscv_vmseq_vx_u8mf8_b64(s0, (uint8_t)'-', vl);

        vuint8mf8_t d1b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 1, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t d2b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 2, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t d3b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 3, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t d4b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 4, stride, vl),
                                               (uint8_t)48, vl);

        vuint8mf8_t f6b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 6, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t f7b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 7, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t f8b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 8, stride, vl),
                                               (uint8_t)48, vl);
        vuint8mf8_t f9b = __riscv_vxor_vx_u8mf8(__riscv_vlse8_v_u8mf8(p + 9, stride, vl),
                                               (uint8_t)48, vl);

        vuint64m1_t d1u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(d1b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t d2u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(d2b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t d3u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(d3b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t d4u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(d4b, 0, vl), 0, vl), 0, vl);

        vuint64m1_t f6u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(f6b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t f7u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(f7b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t f8u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(f8b, 0, vl), 0, vl), 0, vl);
        vuint64m1_t f9u = __riscv_vwaddu_vx_u64m1(
            __riscv_vwaddu_vx_u32mf2(__riscv_vwaddu_vx_u16mf4(f9b, 0, vl), 0, vl), 0, vl);

        vfloat64m1_t d1 = __riscv_vfcvt_f_xu_v_f64m1(d1u, vl);
        vfloat64m1_t d2 = __riscv_vfcvt_f_xu_v_f64m1(d2u, vl);
        vfloat64m1_t d3 = __riscv_vfcvt_f_xu_v_f64m1(d3u, vl);
        vfloat64m1_t d4 = __riscv_vfcvt_f_xu_v_f64m1(d4u, vl);

        vfloat64m1_t f6 = __riscv_vfcvt_f_xu_v_f64m1(f6u, vl);
        vfloat64m1_t f7 = __riscv_vfcvt_f_xu_v_f64m1(f7u, vl);
        vfloat64m1_t f8 = __riscv_vfcvt_f_xu_v_f64m1(f8u, vl);
        vfloat64m1_t f9 = __riscv_vfcvt_f_xu_v_f64m1(f9u, vl);

        vfloat64m1_t x = d1;
        x = __riscv_vfmacc_vf_f64m1(d2, 10.0, x, vl);
        x = __riscv_vfmacc_vf_f64m1(d3, 10.0, x, vl);
        x = __riscv_vfmacc_vf_f64m1(d4, 10.0, x, vl);

        x = __riscv_vfmacc_vf_f64m1(x, 0.1, f6, vl);
        x = __riscv_vfmacc_vf_f64m1(x, 0.01, f7, vl);
        x = __riscv_vfmacc_vf_f64m1(x, 0.001, f8, vl);
        x = __riscv_vfmacc_vf_f64m1(x, 0.0001, f9, vl);

        vfloat64m1_t xneg = __riscv_vfneg_v_f64m1(x, vl);
        x = __riscv_vmerge_vvm_f64m1(x, xneg, neg_mask, vl);
        __riscv_vse64_v_f64m1(out + i, x, vl);
        i += (int)vl;
    }
}
