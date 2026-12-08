const entries=[
 ['Q4_0',2,4.7],['Q4_1',3,5.25],['Q8_0',7,8.65],['Q5_0',8,5.8],['Q5_1',9,6.2],
 ['Q2_K',10,3.1],['Q3_K_S',11,3.65],['Q3_K_M',12,4.0],['Q3_K_L',13,4.35],
 ['Q4_K_S',14,4.8],['Q4_K_M',15,5.05],['Q5_K_S',16,5.66],['Q5_K_M',17,5.86],['Q6_K',18,6.85],
 ['IQ2_XXS',19,2.6,true],['IQ2_XS',20,2.85,true],['Q2_K_S',21,2.9,true],
 ['IQ3_XXS',23,3.4,true],['IQ1_S',24,2.25,true],['IQ4_NL',25,4.65],['IQ3_S',26,3.8,true],
 ['IQ3_M',27,3.9,true],['IQ2_S',28,3.05,true],['IQ2_M',29,3.25,true],['IQ4_XS',30,4.6],
 ['IQ1_M',31,2.45,true],
];
export const formats=Object.fromEntries(entries.map(([name,type,bpw,requiresMatrix=false])=>[name,{name,type,bpw,requiresMatrix}]));
export function listedFormats(help,useMatrix=false){
 return Object.values(formats).filter(f=>new RegExp('^\\s*(?:\\d+\\s+or\\s+)?'+f.name+'(?=\\s|:|$)','mi').test(help)&&
   (useMatrix||!f.requiresMatrix));
}
