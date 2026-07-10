/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6856
 * Dataset record id: teacher::codenet_684d26932b05b8dc_variant_b::grounded_direct_v1
 * sample_id: codenet_684d26932b05b8dc_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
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
int matrix_neighbor_gcd_smooth(const int *src, int rows, int cols, int *dst) {
    int bi = 0;
    long long checksum = 0;

    while (bi < rows) {
        int bj = 0;
        int i_stop = bi + 2;
        if (i_stop > rows) {
            i_stop = rows;
        }

        while (bj < cols) {
            int j_stop = bj + 2;
            if (j_stop > cols) {
                j_stop = cols;
            }

            int i = bi;
            while (i < i_stop) {
                int j = bj;
                while (j < j_stop) {
                    long long sum = 0;
                    int count = 0;
                    int ni = i - 1;

                    while (ni <= i + 1) {
                        int nj = j - 1;
                        while (nj <= j + 1) {
                            if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != i || nj != j)) {
                                long long a = src[i * cols + j];
                                long long b = src[ni * cols + nj];

                                if (a < 0) a = -a;
                                if (b < 0) b = -b;

                                while (b != 0) {
                                    long long rem = a % b;
                                    a = b;
                                    b = rem;
                                }

                                sum += a;
                                count++;
                            }
                            nj++;
                        }
                        ni++;
                    }

                    dst[i * cols + j] = (count > 0) ? (int)(sum / count) : 0;
                    checksum += dst[i * cols + j];
                    j++;
                }
                i++;
            }

            bj += 2;
        }

        bi += 2;
    }

    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_gcd_smooth(const int *src, int rows, int cols, int *dst) {
    long long checksum_scalar = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                long long sum = 0;
                int count = 0;
                for (int ni = i - 1; ni <= i + 1; ++ni) {
                    for (int nj = j - 1; nj <= j + 1; ++nj) {
                        if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != i || nj != j)) {
                            long long a = src[i * cols + j];
                            long long b = src[ni * cols + nj];
                            if (a < 0) a = -a;
                            if (b < 0) b = -b;
                            while (b != 0) {
                                long long rem = a % b;
                                a = b;
                                b = rem;
                            }
                            sum += a;
                            count++;
                        }
                    }
                }
                dst[i * cols + j] = (count > 0) ? (int)(sum / count) : 0;
                checksum_scalar += dst[i * cols + j];
            }
        }
        return (int)checksum_scalar;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint64m2_t vchk_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vlmax);

    for (int i = 0; i < cols; ++i) {
        long long sum = 0;
        int count = 0;
        int row = 0;
        for (int ni = row - 1; ni <= row + 1; ++ni) {
            for (int nj = i - 1; nj <= i + 1; ++nj) {
                if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != row || nj != i)) {
                    long long a = src[row * cols + i];
                    long long b = src[ni * cols + nj];
                    if (a < 0) a = -a;
                    if (b < 0) b = -b;
                    while (b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    sum += a;
                    count++;
                }
            }
        }
        dst[row * cols + i] = (count > 0) ? (int)(sum / count) : 0;
        checksum_scalar += dst[row * cols + i];
    }

    for (int i = 0; i < cols; ++i) {
        long long sum = 0;
        int count = 0;
        int row = rows - 1;
        for (int ni = row - 1; ni <= row + 1; ++ni) {
            for (int nj = i - 1; nj <= i + 1; ++nj) {
                if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != row || nj != i)) {
                    long long a = src[row * cols + i];
                    long long b = src[ni * cols + nj];
                    if (a < 0) a = -a;
                    if (b < 0) b = -b;
                    while (b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    sum += a;
                    count++;
                }
            }
        }
        dst[row * cols + i] = (count > 0) ? (int)(sum / count) : 0;
        checksum_scalar += dst[row * cols + i];
    }

    for (int i = 1; i + 1 < rows; ++i) {
        {
            int j = 0;
            long long sum = 0;
            int count = 0;
            for (int ni = i - 1; ni <= i + 1; ++ni) {
                for (int nj = j - 1; nj <= j + 1; ++nj) {
                    if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != i || nj != j)) {
                        long long a = src[i * cols + j];
                        long long b = src[ni * cols + nj];
                        if (a < 0) a = -a;
                        if (b < 0) b = -b;
                        while (b != 0) {
                            long long rem = a % b;
                            a = b;
                            b = rem;
                        }
                        sum += a;
                        count++;
                    }
                }
            }
            dst[i * cols + j] = (count > 0) ? (int)(sum / count) : 0;
            checksum_scalar += dst[i * cols + j];
        }

        int j = 1;
        int interior_end = cols - 1;
        while (j + (int)vlmax <= interior_end) {
            size_t vl = vlmax;

            const int *p_center = src + i * cols + j;
            vint32m1_t vcenter_i32 = __riscv_vle32_v_i32m1(p_center, vl);
            vint32m1_t vcenter_s = __riscv_vsra_vx_i32m1(vcenter_i32, 31, vl);
            vint32m1_t vcenter_abs_i32 =
                __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vcenter_i32, vcenter_s, vl), vcenter_s, vl);
            vuint32m1_t vcenter = __riscv_vreinterpret_v_i32m1_u32m1(vcenter_abs_i32);

            vuint64m2_t vsum64 = __riscv_vmv_v_x_u64m2(0ull, vl);

            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0) {
                        continue;
                    }
                    const int *p_nei = src + (i + di) * cols + (j + dj);
                    vint32m1_t vnei_i32 = __riscv_vle32_v_i32m1(p_nei, vl);
                    vint32m1_t vnei_s = __riscv_vsra_vx_i32m1(vnei_i32, 31, vl);
                    vint32m1_t vnei_abs_i32 =
                        __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vnei_i32, vnei_s, vl), vnei_s, vl);
                    vuint32m1_t vnei = __riscv_vreinterpret_v_i32m1_u32m1(vnei_abs_i32);

                    vuint32m1_t a = vcenter;
                    vuint32m1_t b = vnei;
                    while (1) {
                        vbool32_t vm = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                        if (__riscv_vcpop_m_b32(vm, vl) == 0) {
                            break;
                        }
                        vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, vm, vl);
                        vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vl);
                        a = __riscv_vmerge_vvm_u32m1(a, b, vm, vl);
                        b = __riscv_vmerge_vvm_u32m1(b, r, vm, vl);
                    }

                    vuint64m2_t gcd64 = __riscv_vzext_vf2_u64m2(a, vl);
                    vsum64 = __riscv_vadd_vv_u64m2(vsum64, gcd64, vl);
                }
            }

            vuint32m1_t vavg_u32 = __riscv_vnsrl_wx_u32m1(vsum64, 3, vl);
            vint32m1_t vavg_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vavg_u32);
            __riscv_vse32_v_i32m1(dst + i * cols + j, vavg_i32, vl);

            vchk_acc = __riscv_vadd_vv_i64m2(vchk_acc, __riscv_vsext_vf2_i64m2(vavg_i32, vl), vl);

            j += (int)vl;
        }

        for (; j < cols - 1; ++j) {
            long long sum = 0;
            for (int ni = i - 1; ni <= i + 1; ++ni) {
                for (int nj = j - 1; nj <= j + 1; ++nj) {
                    if (ni == i && nj == j) {
                        continue;
                    }
                    long long a = src[i * cols + j];
                    long long b = src[ni * cols + nj];
                    if (a < 0) a = -a;
                    if (b < 0) b = -b;
                    while (b != 0) {
                        long long rem = a % b;
                        a = b;
                        b = rem;
                    }
                    sum += a;
                }
            }
            dst[i * cols + j] = (int)(sum / 8);
            checksum_scalar += dst[i * cols + j];
        }

        {
            int j_last = cols - 1;
            long long sum = 0;
            int count = 0;
            for (int ni = i - 1; ni <= i + 1; ++ni) {
                for (int nj = j_last - 1; nj <= j_last + 1; ++nj) {
                    if (ni >= 0 && ni < rows && nj >= 0 && nj < cols && (ni != i || nj != j_last)) {
                        long long a = src[i * cols + j_last];
                        long long b = src[ni * cols + nj];
                        if (a < 0) a = -a;
                        if (b < 0) b = -b;
                        while (b != 0) {
                            long long rem = a % b;
                            a = b;
                            b = rem;
                        }
                        sum += a;
                        count++;
                    }
                }
            }
            dst[i * cols + j_last] = (count > 0) ? (int)(sum / count) : 0;
            checksum_scalar += dst[i * cols + j_last];
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vchk_acc, vzero, vlmax);
    int64_t chk_buf[1];
    __riscv_vse64_v_i64m1(chk_buf, vred, 1);
    return (int)(checksum_scalar + (long long)chk_buf[0]);
}
