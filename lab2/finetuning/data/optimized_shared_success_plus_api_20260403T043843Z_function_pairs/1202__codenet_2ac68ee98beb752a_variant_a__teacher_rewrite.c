/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1202
 * Dataset record id: teacher::codenet_2ac68ee98beb752a_variant_a::grounded_direct_v1
 * sample_id: codenet_2ac68ee98beb752a_variant_a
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
int collect_stride_deltas(const int *data, int n, unsigned char *locked, long long *deltas, int max_deltas)
{
    if (data == 0 || locked == 0 || deltas == 0 || n <= 0 || max_deltas <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        locked[i] = 0;
    }

    int out = 0;
    for (int i = 2; i < n && out < max_deltas; ++i) {
        if (locked[i] == 0) {
            int step = data[i] % 9;
            if (step < 0) {
                step = -step;
            }
            step += 1;

            long long sum = 0;
            for (int j = i + step; j < n; j += step) {
                int cur = *(data + j);
                if (cur > data[i]) {
                    locked[j] = 1;
                    sum += (long long)(cur - data[i]);
                } else {
                    sum += (long long)(data[i] - cur);
                }
            }

            deltas[out++] = sum;
        }
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_stride_deltas(const int *data, int n, unsigned char *locked, long long *deltas, int max_deltas)
{
    if (data == 0 || locked == 0 || deltas == 0 || n <= 0 || max_deltas <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        locked[i] = 0;
    }

    int out = 0;

    for (int i = 2; i < n && out < max_deltas; ++i) {
        if (locked[i] == 0) {
            int pivot = data[i];
            int step = pivot % 9;
            if (step < 0) {
                step = -step;
            }
            step += 1;

            long long sum = 0;

            int j = i + step;
            if (j < n) {
                int count = (n - j + step - 1) / step;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                const ptrdiff_t data_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
                const ptrdiff_t lock_stride = (ptrdiff_t)step;

                const int32_t *data_ptr = (const int32_t *)(data + j);
                uint8_t *lock_ptr = (uint8_t *)(locked + j);

                int vec_iters = count / (int)vl;
                int rem = count - vec_iters * (int)vl;

                __riscv_vsetvl_e64m2(vl);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                for (int it = 0; it < vec_iters; ++it) {
                    __riscv_vsetvl_e32m1(vl);
                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(data_ptr, data_stride, vl);

                    vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vcur, pivot, vl);
                    __riscv_vsetvl_e8mf4(vl);
                    vuint8mf4_t vone = __riscv_vmv_v_x_u8mf4(1, vl);
                    __riscv_vsse8_v_u8mf4_m(mgt, lock_ptr, lock_stride, vone, vl);

                    __riscv_vsetvl_e32m1(vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vcur, pivot, vl);
                    vint32m1_t sign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
                    vint32m1_t x = __riscv_vxor_vv_i32m1(vdiff, sign, vl);
                    vint32m1_t vabs32 = __riscv_vsub_vv_i32m1(x, sign, vl);

                    __riscv_vsetvl_e64m2(vl);
                    vint64m2_t vabs64 = __riscv_vsext_vf2_i64m2(vabs32, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vabs64, vl);

                    data_ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
                    lock_ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
                }

                if (vec_iters > 0) {
                    __riscv_vsetvl_e64m2(vl);
                    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vl);
                    long long partial = 0;
                    __riscv_vse64_v_i64m1((int64_t *)&partial, vred, 1);
                    sum += partial;
                }

                for (int k = 0; k < rem; ++k) {
                    int cur = (int)*data_ptr;
                    if (cur > pivot) {
                        *lock_ptr = 1;
                        sum += (long long)(cur - pivot);
                    } else {
                        sum += (long long)(pivot - cur);
                    }
                    data_ptr += step;
                    lock_ptr += step;
                }
            }

            deltas[out++] = sum;
        }
    }

    return out;
}
