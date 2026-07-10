/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6469
 * Dataset record id: teacher::codenet_1618870194e50472_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1618870194e50472_variant_a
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
int slice_stride_relu_sum(const int *msg, int n, int begin, int end, int step,
                          int *t_msg, int t_cap, int *sum_out) {
    if (!msg || !t_msg || !sum_out || n <= 0 || t_cap <= 0) {
        return -1;
    }

    if (step <= 0) {
        step = 1;
    }
    if (begin < 0) {
        begin = 0;
    }
    if (end > n) {
        end = n;
    }
    if (begin >= end) {
        t_msg[0] = 0;
        *sum_out = 0;
        return 0;
    }

    int cnt = 0;
    int acc = 0;

    for (int i = begin; i < end; i += step) {
        int v = msg[i];
        if (v < 0) {
            v = 0;
        }

        acc += v;
        if (cnt < t_cap - 1) {
            t_msg[cnt] = v;
            cnt++;
        }
    }

    t_msg[cnt] = 0;
    *sum_out = acc;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int slice_stride_relu_sum(const int *msg, int n, int begin, int end, int step, int *t_msg, int t_cap, int *sum_out)
{
    if (!msg || !t_msg || !sum_out || n <= 0 || t_cap <= 0) {
        return -1;
    }

    if (step <= 0) {
        step = 1;
    }
    if (begin < 0) {
        begin = 0;
    }
    if (end > n) {
        end = n;
    }
    if (begin >= end) {
        t_msg[0] = 0;
        *sum_out = 0;
        return 0;
    }

    const long long span = (long long)end - (long long)begin;
    const long long step_ll = (long long)step;
    const int count = (int)((span + step_ll - 1LL) / step_ll);
    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = vzero;

    for (int i = 0; i < count; i += (int)vl) {
        const size_t rem = (size_t)(count - i);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);
        const int *base = msg + begin + i * step;
        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vl);
        vx = __riscv_vmerge_vvm_i32m1(vzero, vx, m, vl);
        const vint32m1_t vrelu = __riscv_vmax_vv_i32m1(vx, vzero, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vrelu, vl);
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    const int acc = __riscv_vmv_x_s_i32m1_i32(vred);

    int cnt = count;
    if (cnt > t_cap - 1) {
        cnt = t_cap - 1;
    }
    for (int i = 0; i < cnt; ) {
        const size_t vl2 = __riscv_vsetvl_e32m1((size_t)(cnt - i));
        const vint32m1_t vz2 = __riscv_vmv_v_x_i32m1(0, vl2);
        const vint32m1_t vx = __riscv_vlse32_v_i32m1(msg + begin + i * step, byte_stride, vl2);
        const vint32m1_t vrelu = __riscv_vmax_vv_i32m1(vx, vz2, vl2);
        __riscv_vse32_v_i32m1(t_msg + i, vrelu, vl2);
        i += (int)vl2;
    }

    t_msg[cnt] = 0;
    *sum_out = acc;
    return cnt;
}
