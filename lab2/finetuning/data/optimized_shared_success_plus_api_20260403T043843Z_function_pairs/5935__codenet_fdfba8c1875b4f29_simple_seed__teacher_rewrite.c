/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5935
 * Dataset record id: teacher::codenet_fdfba8c1875b4f29_simple_seed::grounded_direct_v1
 * sample_id: codenet_fdfba8c1875b4f29_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int encode_mcxi(int n, const char *mcxi, char *out) {
    int pos = 0;
    int tmp;
    for (int i = 3, div = 1000; i >= 0; --i, div /= 10) {
        tmp = n / div;
        if (tmp > 1) {
            out[pos++] = (char)(tmp + '0');
            out[pos++] = mcxi[i];
            n -= tmp * div;
        } else if (tmp == 1) {
            out[pos++] = mcxi[i];
            n -= div;
        }
    }
    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode_mcxi(int n, const char *mcxi, char *out)
{
    int pos = 0;

    int32_t q[4];
    int32_t qh[4];

    q[0] = (int32_t)(n / 1000);
    q[1] = (int32_t)(n / 100);
    q[2] = (int32_t)(n / 10);
    q[3] = (int32_t)n;

    qh[0] = 0;
    qh[1] = q[0];
    qh[2] = q[1];
    qh[3] = q[2];

    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vq = __riscv_vle32_v_i32m1(q, vl);
    const vint32m1_t vqh = __riscv_vle32_v_i32m1(qh, vl);
    const vint32m1_t vneg10qh = __riscv_vmul_vx_i32m1(vqh, -10, vl);
    vint32m1_t vd = __riscv_vadd_vv_i32m1(vq, vneg10qh, vl);

    const int d0 = __riscv_vmv_x_s_i32m1_i32(vd);
    vd = __riscv_vslidedown_vx_i32m1(vd, 1, vl);
    const int d1 = __riscv_vmv_x_s_i32m1_i32(vd);
    vd = __riscv_vslidedown_vx_i32m1(vd, 1, vl);
    const int d2 = __riscv_vmv_x_s_i32m1_i32(vd);
    vd = __riscv_vslidedown_vx_i32m1(vd, 1, vl);
    const int d3 = __riscv_vmv_x_s_i32m1_i32(vd);

    if (d0 > 1) {
        out[pos++] = (char)(d0 + '0');
        out[pos++] = mcxi[3];
    } else if (d0 == 1) {
        out[pos++] = mcxi[3];
    }

    if (d1 > 1) {
        out[pos++] = (char)(d1 + '0');
        out[pos++] = mcxi[2];
    } else if (d1 == 1) {
        out[pos++] = mcxi[2];
    }

    if (d2 > 1) {
        out[pos++] = (char)(d2 + '0');
        out[pos++] = mcxi[1];
    } else if (d2 == 1) {
        out[pos++] = mcxi[1];
    }

    if (d3 > 1) {
        out[pos++] = (char)(d3 + '0');
        out[pos++] = mcxi[0];
    } else if (d3 == 1) {
        out[pos++] = mcxi[0];
    }

    out[pos] = '\0';
    return pos;
}
