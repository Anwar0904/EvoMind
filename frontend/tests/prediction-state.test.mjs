import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const source=readFileSync(new URL('../lib/prediction-state.ts',import.meta.url),'utf8');
const compiled=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ES2022}}).outputText;
const {parseSchema,parsePredictions}=await import('data:text/javascript;base64,'+Buffer.from(compiled).toString('base64'));
const schema={job_id:'job',task:'classification',model_id:'model',bundle_sha256:'a'.repeat(64),feature_columns:['x','category'],target_column:'y',max_rows:10000,max_bytes:10485760};
const result={job_id:'job',task:'classification',model_id:'model',bundle_sha256:schema.bundle_sha256,row_count:2,predictions:['high','low'],classes:['high','low'],probabilities:[[.9,.1],[.2,.8]],actual_fit_evaluations:0,actual_model_calls:0,test_rescored:false};
test('prediction schema binds exact model, job, task and export hash',()=>{
 assert.deepEqual(parseSchema(schema,'job','model','classification',schema.bundle_sha256),schema);
 for(const changes of [{job_id:'other'},{model_id:'other'},{task:'regression'},{bundle_sha256:'b'.repeat(64)},{feature_columns:['x','x']},{feature_columns:['y']},{max_rows:100000}])assert.throws(()=>parseSchema({...schema,...changes},'job','model','classification',schema.bundle_sha256));
});
test('classification results preserve row order and validate all probability columns',()=>{
 assert.deepEqual(parsePredictions(result,schema),result);
 for(const changes of [{row_count:3},{predictions:['bad','low']},{classes:['high','high']},{probabilities:[[NaN,.1],[.2,.8]]},{probabilities:[[.9,.9],[.2,.8]]},{probabilities:[[1],[.2,.8]]},{model_id:'other'},{actual_fit_evaluations:1},{actual_model_calls:1},{test_rescored:true}])assert.throws(()=>parsePredictions({...result,...changes},schema));
});
test('regression results require finite numbers and exact row count',()=>{
 const s={...schema,task:'regression'},r={...result,task:'regression',predictions:[1.25,-2.5]};
 assert.deepEqual(parsePredictions(r,s).predictions,[1.25,-2.5]);
 for(const predictions of [[NaN,2],[Infinity,2],['2',3],[1]])assert.throws(()=>parsePredictions({...r,predictions},s));
});
