/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3284
 * Dataset record id: teacher::codenet_7c5b14820ee822ee_variant_a::grounded_direct_v1
 * sample_id: codenet_7c5b14820ee822ee_variant_a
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
int count_strided_quadruples(const int *values, int n, int target, int stride, int *hit_count) {
    if (!values || !hit_count || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        hit_count[i] = 0;
    }

    int total = 0;
    for (int a = 0; a < n; a += stride) {
        const int *pa = values + a;
        for (int b = a + stride; b < n; b += stride) {
            const int *pb = values + b;
            int partial_ab = *pa + *pb;

            for (int c = b + stride; c < n; c += stride) {
                const int *pc = values + c;
                int partial_abc = partial_ab + *pc;

                for (int d = c + stride; d < n; d += stride) {
                    const int *pd = values + d;
                    if (partial_abc + *pd == target) {
                        ++total;
                        hit_count[a] += 1;
                        hit_count[b] += 1;
                        hit_count[c] += 1;
                        hit_count[d] += 1;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruples(const int *values, int n, int target, int stride, int *hit_count)
{
    if (!values || !hit_count || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hit_count + i), vz, vl);
        i += (int)vl;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int stride_is_one = (stride == 1);

    for (int a = 0; a < n; a += stride) {
        int va = values[a];
        for (int b = a + stride; b < n; b += stride) {
            int partial_ab = va + values[b];
            for (int c = b + stride; c < n; c += stride) {
                int partial_abc = partial_ab + values[c];
                int d_start = c + stride;
                if (d_start >= n) {
                    continue;
                }

                const int want = target - partial_abc;
                int hits = 0;

                if (stride_is_one) {
                    size_t vl0 = __riscv_vsetvl_e32m1((size_t)(n - d_start));
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);
                    for (int d = d_start; d < n; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - d));
                        const int32_t *pd = (const int32_t *)(values + d);
                        vint32m1_t vd = __riscv_vle32_v_i32m1(pd, vl);
                        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vd, want, vl);

                        int32_t *ph = (int32_t *)(hit_count + d);
                        vint32m1_t vh = __riscv_vle32_v_i32m1(ph, vl);
                        vh = __riscv_vadd_vx_i32m1_m(m, vh, 1, vl);
                        __riscv_vse32_v_i32m1(ph, vh, vl);

                        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
                        d += (int)vl;
                    }
                    (void)__riscv_vsetvl_e32m1(vl0);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl0);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vz, vl0);
                    hits = __riscv_vmv_x_s_i32m1_i32(vred);
                } else {
                    int count = (n - d_start + stride - 1) / stride;
                    size_t vl0 = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

                    for (int pos = 0; pos < count; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
                        const int32_t *pd = (const int32_t *)(values + d_start + pos * stride);
                        vint32m1_t vd = __riscv_vlse32_v_i32m1(pd, byte_stride, vl);
                        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vd, want, vl);

                        int32_t *ph = (int32_t *)(hit_count + d_start + pos * stride);
                        vint32m1_t vh = __riscv_vlse32_v_i32m1(ph, byte_stride, vl);
                        vh = __riscv_vadd_vx_i32m1_m(m, vh, 1, vl);
                        __riscv_vsse32_v_i32m1(ph, byte_stride, vh, vl);

                        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
                        pos += (int)vl;
                    }
                    (void)__riscv_vsetvl_e32m1(vl0);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl0);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vz, vl0);
                    hits = __riscv_vmv_x_s_i32m1_i32(vred);
                }

                if (hits) {
                    total += hits;
                    hit_count[a] += hits;
                    hit_count[b] += hits;
                    hit_count[c] += hits;
                }
            }
        }
    }

    return total;
}
