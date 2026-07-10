/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1818
 * Dataset record id: teacher::codenet_41659505cbe1f26f_variant_a::grounded_direct_v1
 * sample_id: codenet_41659505cbe1f26f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int mark_and_reduce_stride(int n, int stride, unsigned char *mask, const int *values, int values_len)
{
    if (n < 2 || stride <= 0 || mask == 0 || values == 0 || values_len <= 0) {
        return 0;
    }

    int acc = 0;
    for (int p = 2; p * p <= n; ++p) {
        if (mask[p]) {
            for (int i = p * p; i <= n; i += p) {
                if (mask[i]) {
                    mask[i] = 0;
                    int off = i * stride;
                    if (off < values_len) {
                        acc -= values[off];
                    }
                }
            }
        }
    }

    for (int i = 2; i <= n; ++i) {
        int off = i * stride;
        if (off >= values_len) {
            break;
        }
        if (mask[i]) {
            acc += values[off];
        } else if ((i & 1) == 0) {
            acc += values[off] / 2;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_and_reduce_stride(int n, int stride, unsigned char *mask, const int *values, int values_len)
{
    if (n < 2 || stride <= 0 || mask == 0 || values == 0 || values_len <= 0) {
        return 0;
    }

    int acc = 0;
    for (int p = 2; p * p <= n; ++p) {
        if (mask[p]) {
            for (int i = p * p; i <= n; i += p) {
                if (mask[i]) {
                    mask[i] = 0;
                    int off = i * stride;
                    if (off < values_len) {
                        acc -= values[off];
                    }
                }
            }
        }
    }

    int end = n;
    int max_i = (values_len - 1) / stride;
    if (end > max_i) {
        end = max_i;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 2; i <= end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i + 1));
        vint32m1_t vv = __riscv_vlse32_v_i32m1(values + i * stride, byte_stride, vl);

        vuint8mf4_t mbytes = __riscv_vle8_v_u8mf4((const uint8_t *)(mask + i), vl);
        vbool32_t mmask = __riscv_vmsne_vx_u8mf4_b32(mbytes, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t lane_lsb = __riscv_vand_vx_u32m1(vid, 1, vl);
        vbool32_t meven = ((i & 1) == 0) ? __riscv_vmseq_vx_u32m1_b32(lane_lsb, 0, vl)
                                         : __riscv_vmseq_vx_u32m1_b32(lane_lsb, 1, vl);

        vint32m1_t half = __riscv_vsra_vx_i32m1(vv, 1, vl);
        vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vl);
        vint32m1_t val_lsb = __riscv_vand_vx_i32m1(vv, 1, vl);
        vint32m1_t corr = __riscv_vand_vv_i32m1(sign, val_lsb, vl);
        half = __riscv_vadd_vv_i32m1(half, corr, vl);

        vint32m1_t contrib = __riscv_vmv_v_x_i32m1(0, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, half, meven, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, vv, mmask, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    acc += __riscv_vmv_x_s_i32m1_i32(vred);

    return acc;
}
