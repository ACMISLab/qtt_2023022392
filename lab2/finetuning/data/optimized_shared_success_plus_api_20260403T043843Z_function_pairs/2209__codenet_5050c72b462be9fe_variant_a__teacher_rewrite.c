/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2209
 * Dataset record id: teacher::codenet_5050c72b462be9fe_variant_a::grounded_direct_v1
 * sample_id: codenet_5050c72b462be9fe_variant_a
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
int reduce_stride_with_gcd(long long *arr, int n, int stride, long long target_floor) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n && arr[i] <= 0) {
        i += stride;
    }
    if (i >= n) {
        return 0;
    }

    long long running_gcd = arr[i];
    int changed = 0;
    i += stride;

    while (i < n) {
        long long v = arr[i];
        if (v > 0) {
            long long a = running_gcd;
            long long b = v;
            while (a != b) {
                if (a > b) {
                    a = a - b;
                } else {
                    b = b - a;
                }
            }
            running_gcd = a;

            if (arr[i] > target_floor) {
                long long nv = arr[i] - running_gcd;
                if (nv < target_floor) {
                    nv = target_floor;
                }
                if (nv != arr[i]) {
                    arr[i] = nv;
                    changed++;
                }
            } else if (arr[i] < target_floor && running_gcd > 1) {
                long long nv = arr[i] + (running_gcd - 1);
                if (nv > target_floor) {
                    nv = target_floor;
                }
                if (nv != arr[i]) {
                    arr[i] = nv;
                    changed++;
                }
            }
        }
        i += stride;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_with_gcd(long long *arr, int n, int stride, long long target_floor)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n && arr[i] <= 0) {
        i += stride;
    }
    if (i >= n) {
        return 0;
    }

    long long running_gcd = arr[i];
    int changed = 0;
    i += stride;

    while (i < n && running_gcd != 1) {
        long long v = arr[i];
        if (v > 0) {
            long long a = running_gcd;
            long long b = v;
            while (b != 0) {
                long long t = a % b;
                a = b;
                b = t;
            }
            running_gcd = a;

            long long nv = v;
            if (v > target_floor) {
                nv = v - running_gcd;
                if (nv < target_floor) {
                    nv = target_floor;
                }
            } else if (v < target_floor && running_gcd > 1) {
                nv = v + (running_gcd - 1);
                if (nv > target_floor) {
                    nv = target_floor;
                }
            }

            if (nv != v) {
                arr[i] = nv;
                changed++;
            }
        }
        i += stride;
    }

    if (i >= n) {
        return changed;
    }

    if (running_gcd == 1) {
        size_t remaining = (size_t)((n - i + stride - 1) / stride);
        if (remaining) {
            size_t vlmax = __riscv_vsetvl_e64m1(remaining);
            vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);
            uint64_t tmp[vlmax];
            const long long stride_bytes = (long long)stride * (long long)sizeof(long long);

            while (i < n) {
                size_t rem = (size_t)((n - i + stride - 1) / stride);
                size_t vl = __riscv_vsetvl_e64m1(rem);

                vint64m1_t vv = __riscv_vlse64_v_i64m1((const int64_t *)(arr + i), stride_bytes, vl);
                vbool64_t mchg = (target_floor >= 0) ? __riscv_vmsgt_vx_i64m1_b64(vv, target_floor, vl)
                                                    : __riscv_vmsgt_vx_i64m1_b64(vv, 0, vl);

                vint64m1_t vdec = __riscv_vsub_vx_i64m1(vv, 1, vl);
                __riscv_vsse64_v_i64m1_m(mchg, (int64_t *)(arr + i), stride_bytes, vdec, vl);

                vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
                vuint64m1_t ones = __riscv_vmv_v_x_u64m1(1, vl);
                __riscv_vse64_v_u64m1(tmp, z, vl);
                __riscv_vse64_v_u64m1_m(mchg, tmp, ones, vl);
                vuint64m1_t inc = __riscv_vle64_v_u64m1((const uint64_t *)tmp, vl);
                vacc = __riscv_vadd_vv_u64m1(vacc, inc, vl);

                i += (int)(vl * (size_t)stride);
            }

            __riscv_vsetvl_e64m1(vlmax);
            vuint64m1_t red = __riscv_vredsum_vs_u64m1_u64m1(vacc, __riscv_vmv_v_x_u64m1(0, vlmax), vlmax);
            uint64_t add = __riscv_vmv_x_s_u64m1_u64(red);
            changed += (int)add;
        }
        return changed;
    }

    while (i < n) {
        long long v = arr[i];
        if (v > 0) {
            long long a = running_gcd;
            long long b = v;
            while (b != 0) {
                long long t = a % b;
                a = b;
                b = t;
            }
            running_gcd = a;

            long long nv = v;
            if (v > target_floor) {
                nv = v - running_gcd;
                if (nv < target_floor) {
                    nv = target_floor;
                }
            } else if (v < target_floor && running_gcd > 1) {
                nv = v + (running_gcd - 1);
                if (nv > target_floor) {
                    nv = target_floor;
                }
            }

            if (nv != v) {
                arr[i] = nv;
                changed++;
            }
        }
        i += stride;
    }

    return changed;
}
