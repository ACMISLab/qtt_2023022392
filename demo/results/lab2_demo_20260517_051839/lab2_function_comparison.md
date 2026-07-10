# Lab2 Demo Function Comparison

- Run: `lab2_demo_20260517_051839`
- Results directory: `demo/results/lab2_demo_20260517_051839`
- Commands: `demo/results/lab2_demo_20260517_051839/commands.txt`

## Exp1 TSVC52 / s3113

| Field | Value |
| --- | --- |
| Success | yes |
| Checksum match | yes |
| Speedup | 10.88x |
| Iterations | 0 |
| CSV | `demo/results/lab2_demo_20260517_051839/lab2_tsvc_s3113.csv` |
| Log | `demo/results/lab2_demo_20260517_051839/lab2_exp1_tsvc_s3113.log` |

### Original Function

```c
real_t s3113(struct args_t * func_args)
{

//    reductions
//    maximum of absolute value

    initialise_arrays(__func__);
    gettimeofday(&func_args->t1, NULL);

    real_t max;
    for (int nl = 0; nl < iterations*4; nl++) {
        max = ABS(a[0]);
        for (int i = 0; i < LEN_1D; i++) {
            if ((ABS(a[i])) > max) {
                max = ABS(a[i]);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, max);
    }

    gettimeofday(&func_args->t2, NULL);
    return max;
}
```

### Optimized Function

```c
real_t s3113(struct args_t * func_args)
{
    initialise_arrays(__func__);
    gettimeofday(&func_args->t1, NULL);

    real_t max;
    for (int nl = 0; nl < iterations * 4; nl++) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)LEN_1D);
        vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        for (int i = 0; i < LEN_1D; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(LEN_1D - i));
            vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
            vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(va, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, vabs, vl);
            i += (int)vl;
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vinit, vlmax);
        max = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, max);
    }

    gettimeofday(&func_args->t2, NULL);
    return max;
}
```

## Exp3 Vector53 / HalfvecL2SquaredDistanceDefault

| Field | Value |
| --- | --- |
| Success | yes |
| Checksum match | yes |
| Speedup | 3.38x |
| Iterations | 0 |
| CSV | `demo/results/lab2_demo_20260517_051839/lab2_vector53_HalfvecL2SquaredDistanceDefault.csv` |
| Log | `demo/results/lab2_demo_20260517_051839/lab2_exp3_vector53_halfvec_l2.log` |

### Original Function

```c
float
HalfvecL2SquaredDistanceDefault(int dim, half * ax, half * bx)
{
	float		distance = 0.0;

	/* Auto-vectorized */
	for (int i = 0; i < dim; i++)
	{
		float		diff = HalfToFloat4(ax[i]) - HalfToFloat4(bx[i]);

		distance += diff * diff;
	}

	return distance;
}
```

### Optimized Function

```c
float HalfvecL2SquaredDistanceDefault(int dim, half *ax, half *bx)
{
    if (dim <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e16m1((size_t)dim);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int i = 0;
    while (i < dim) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(dim - i));

        vfloat16m1_t vax = __riscv_vle16_v_f16m1((const _Float16 *)(ax + i), vl);
        vfloat16m1_t vbx = __riscv_vle16_v_f16m1((const _Float16 *)(bx + i), vl);

        vfloat32m2_t vax32 = __riscv_vfwcvt_f_f_v_f32m2(vax, vl);
        vfloat32m2_t vbx32 = __riscv_vfwcvt_f_f_v_f32m2(vbx, vl);
        vfloat32m2_t vdiff = __riscv_vfsub_vv_f32m2(vax32, vbx32, vl);
        vfloat32m2_t vsq = __riscv_vfmul_vv_f32m2(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f32m2(vacc, vsq, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m2_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
```
