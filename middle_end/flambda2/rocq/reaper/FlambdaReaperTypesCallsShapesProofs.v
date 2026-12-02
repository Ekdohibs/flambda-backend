(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The simulation of the unboxing across calls
   (FlambdaReaperUnboxingRefinesCallsSimProofs.v) with the shapes of the
   results of code kept at its return continuation, and the returns of code
   told apart from the states within wrappers, for the types at the returns
   of code (FlambdaReaperTypesCallsAtReturnSpec.v). This file needs no
   review.

   The relation of FlambdaReaperUnboxingRefinesCallsSimProofs.v
   ([related2]) holds the shapes of the continuations in scope in a map [K]
   that it does not tie to the code whose body the first run is in: [K] is
   any map that relates the terms ([uc]), as is the map stored with a
   handler ([cont_rel_closure]), and a state within a wrapper of both runs
   ([related_pending]) carries the shapes of the continuation that the
   wrapper applies and the values of its arguments, with no environment.
   So at a return of code the arguments are related at shapes that need not
   be those of the results of the code ([cs_results]), and the state may be
   one within wrappers, with no relation of the environments.

   The relation here ([related2], with [cont_rel], [conts_rel] and
   [statics_rel]) is that one with what keeps them, read off the names of
   the continuations, for any [RK] and [NWR]:
   - [RK k id] when [k] is the return continuation of the code [id]. Each
     map of shapes [K] of the relation gives such a continuation the shape
     of the results of the code, [ret_entry] ([GK], [GN]): the body of code
     is related at [code_K_of], a handler that the terms bind is no return
     continuation ([IE] of the term of the first run: no handler that it
     binds, in its code too, is a return continuation, and each code that
     it binds is [code_ok]: its return continuation is of no other code,
     its exception continuation is none, and no other is free in its body),
     and each return continuation free in the term of the first run is in
     [K] ([FV]); a handler stores [GK] of its map, [IE] and [FV] of its body
     and of its recursive handlers ([IR], [FVR]); the static environment of
     the first run holds code of which [IE] holds ([SOK], in
     [statics_rel]); a wrapper of both runs keeps [GN] of the continuation
     that it applies ([cont_rel_wrap_both], [related_pending]).
   - [NWR k] when no handler of the first program applies [k] as its whole
     body ([IE], [FlambdaReaperTypesCallsAtReturnSpec.forwards]): a wrapper
     of both runs keeps that its continuation is not of [NWR]
     ([cont_rel_wrap_both], [related_pending]), as the wrapper is a handler
     of the first run whose body applies it.
   The lemmas are those of FlambdaReaperUnboxingRefinesCallsSimProofs.v,
   from the section [Conts] on, with what is added; an [Apply_cont] of
   [related_main] is answered as a state of [related_pending0], which is
   [related_pending] without [GN] and [NWR]. [related2_answered] is the
   same statement, so that the relation is a shrinking simulation, and
   [uc_reach] the states that it reaches from terms related by [uc] with
   no continuation in scope, the first of [IE] and with no return
   continuation free ([FV]). At a state of the first run at an
   [Apply_cont] to a continuation:
   - of the return continuation of code [id] by [RK], which returns
     ([return_shapes]): the second run is at an [Apply_cont] to the same
     continuation, and the values of the arguments are related at the
     shapes of the results of the code ([vrel (cs_results cs)]);
   - of [NWR] ([return_main]): the states are related by [related_main],
     with their environments.
   With [RK] empty, [IE] and [FV] hold of any term that [NWR] does not
   contradict (FlambdaReaperTypesCallsAtReturnProofs.IE_none). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaBindersSpec FlambdaWellFormedSpec
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec
  FlambdaPrimitiveSpec FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperFlowSpec FlambdaReaperRebuildSpec FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperTypesCallsAtReturnSpec.
From OxCamlFlambda2 Require FlambdaHeapSpec
  FlambdaReaperUnboxingRefinesHeapProofs
  FlambdaReaperTypesCallsExitProofs.
Import ListNotations.

(* ======================================================================== *)
(* The continuations and the code that a term binds                         *)
(* ======================================================================== *)

(* The handlers that a term binds, in its handlers and its code too. *)
Fixpoint handler_conts (e : expr) : list continuation :=
  match e with
  | Let _ _ _ body => handler_conts body
  | Let_static bindings body =>
    flat_map binding_handler_conts bindings ++ handler_conts body
  | Let_cont_non_recursive k h body =>
    k :: handler_handler_conts h ++ handler_conts body
  | Let_cont_recursive handlers body =>
    map fst handlers
    ++ flat_map (fun '(_, h) => handler_handler_conts h) handlers
    ++ handler_conts body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => []
  end
with handler_handler_conts (h : continuation_handler) : list continuation :=
  match h with
  | Handler _ _ handler => handler_conts handler
  end
with binding_handler_conts (binding : static_binding) : list continuation :=
  match binding with
  | Bind_code _ c => code_handler_conts c
  | Bind_deleted_code _ | Bind_symbol _ _ => []
  end
with code_handler_conts (c : code) : list continuation :=
  match c with
  | Code _ _ _ _ _ body => handler_conts body
  end.

(* The code that a term binds, in its handlers and its code too. *)
Fixpoint codes_deep (e : expr) : list (code_id * code) :=
  match e with
  | Let _ _ _ body => codes_deep body
  | Let_static bindings body =>
    flat_map binding_codes_deep bindings ++ codes_deep body
  | Let_cont_non_recursive _ h body =>
    handler_codes_deep h ++ codes_deep body
  | Let_cont_recursive handlers body =>
    flat_map (fun '(_, h) => handler_codes_deep h) handlers
    ++ codes_deep body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => []
  end
with handler_codes_deep (h : continuation_handler) : list (code_id * code) :=
  match h with
  | Handler _ _ handler => codes_deep handler
  end
with binding_codes_deep (binding : static_binding) : list (code_id * code) :=
  match binding with
  | Bind_code id c => (id, c) :: code_codes_deep c
  | Bind_deleted_code _ | Bind_symbol _ _ => []
  end
with code_codes_deep (c : code) : list (code_id * code) :=
  match c with
  | Code _ _ _ _ _ body => codes_deep body
  end.

(* ======================================================================== *)
(* The relation                                                             *)
(* ======================================================================== *)

Section Shapes.

Variable M : list (node * unboxed_fields).
Hypothesis M_distinct : distinct (field_variables M) = true.
Variable dead : list variable.
Variable CS : code_id -> option code_shape.
Variable NR : code_id -> bool.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable OV : code_id -> Prop.
Variable REM : code_id -> Prop.
(* [RK k id]: [k] is the return continuation of the code [id] of the first
   program. *)
Variable RK : continuation -> code_id -> Prop.
(* Continuations that no handler of the first program applies as its whole
   body: a state of the first run within a wrapper of both runs applies no
   such continuation. *)
Variable NWR : continuation -> Prop.

(* The shape of the return continuation of the code [id] in its body
   ([code_K_of]). *)
Definition ret_entry (id : code_id) (cs : code_shape) : kshape :=
  if NR id then never_ksh
  else Kshape (cs_results cs) (cs_result_kinds cs) true.

(* The shape [ksh] of [k], where [k] is the return continuation of code, is
   that of the results of the code. *)
Definition GN (k : continuation) (ksh : kshape) : Prop :=
  ∀ (id : code_id) (cs : code_shape),
    RK k id -> CS id = Some cs -> ksh = ret_entry id cs.

Definition GK (K : finite_map kshape) : Prop :=
  ∀ (k : continuation) (ksh : kshape), lookup k K = Some ksh -> GN k ksh.

(* Code whose return continuation is, by [RK], of no other code, whose
   exception continuation is no return continuation, and in whose body
   no other return continuation is free. *)
Definition code_ok (id : code_id) (c : code) : Prop :=
  (∀ id' : code_id, RK (code_return_continuation c) id' -> id' = id)
  ∧ (∀ id' : code_id, ~ RK (code_exn_continuation c) id')
  ∧ ∀ (k : continuation) (id' : code_id),
      k ∈ free_continuations_of_expr (code_body c) -> RK k id' ->
      k = code_return_continuation c ∨ k = code_exn_continuation c.

(* Each return continuation free in [e] is described by [K]. *)
Definition FV (e : expr) (K : finite_map kshape) : Prop :=
  ∀ (k : continuation) (id : code_id),
    k ∈ free_continuations_of_expr e -> RK k id -> lookup k K <> None.

Definition FVR (rec : list (continuation * continuation_handler))
    (K : finite_map kshape) : Prop :=
  ∀ (k : continuation) (ps : list variable) (md : handler_metadata)
    (h : expr),
    (k, Handler ps md h) ∈ rec -> FV h K.

(* A term none of whose handlers is a return continuation, whose code is
   [code_ok], and none of whose handlers applies a continuation of [NWR]
   as its whole body. *)
Definition IE (e : expr) : Prop :=
  (∀ (k : continuation) (id : code_id), k ∈ handler_conts e -> ~ RK k id)
  ∧ (∀ (id : code_id) (c : code), (id, c) ∈ codes_deep e -> code_ok id c)
  ∧ ∀ k : continuation, k ∈ forwards e -> ~ NWR k.

(* Recursive handlers: none is a return continuation, and [IE] holds of
   their bodies. *)
Definition IR (rec : list (continuation * continuation_handler)) : Prop :=
  (∀ (k : continuation) (id : code_id), k ∈ map fst rec -> ~ RK k id)
  ∧ ∀ (k : continuation) (ps : list variable) (md : handler_metadata)
      (h : expr),
      (k, Handler ps md h) ∈ rec -> IE h.

(* The code of a static environment. *)
Definition SOK (S : static_env) : Prop :=
  ∀ (id : code_id) (c : code),
    lookup id (static_code S) = Some c -> code_ok id c ∧ IE (code_body c).

Definition statics_rel (S S' : static_env) : Prop :=
  static_values S' = static_values S
  ∧ map fst (static_code S') = map fst (static_code S)
  ∧ (∀ (id : code_id) (c : code),
       lookup id (static_code S) = Some c ->
       ∃ c' : code,
         lookup id (static_code S') = Some c'
         ∧ code_rel M dead CS NR RCH OV REM id c c')
  ∧ SOK S.

Inductive cont_rel : kshape -> cont_value -> cont_value -> Prop :=
  | cont_rel_closure (ksh : kshape) (sh0 : list pshape)
      (ps ps' : list (variable * flambda_kind))
      (metadata metadata' : handler_metadata) (handler handler' : expr)
      (vars vars' : env) (K S : finite_map kshape) (conts conts' : cont_env)
      (recursive recursive' : list (continuation * continuation_handler)) :
    params_rel2 M dead sh0 ps ps' ->
    transport (ks_shapes ksh) sh0 (ks_kinds ksh) ->
    hm_params_kinds metadata = map snd ps ->
    hm_params_kinds metadata' = map snd ps' ->
    ks_kinds ksh = map snd ps ->
    uc M dead CS NR RCH OV REM (S ++ K) handler handler' ->
    env_rel2 M dead vars vars' ->
    conts_rel K conts conts' ->
    uc_handlers M dead CS NR RCH OV REM (S ++ K) recursive recursive' S ->
    sks_follow2 sh0 (hm_params_subkinds metadata)
      (hm_params_subkinds metadata') ->
    GK K -> IE handler -> IR recursive ->
    FV handler (S ++ K) -> FVR recursive (S ++ K) ->
    cont_rel ksh
      (Closure (Handler (map fst ps) metadata handler) vars conts recursive)
      (Closure (Handler (map fst ps') metadata' handler') vars' conts'
         recursive')
  | cont_rel_outer (ksh : kshape) (k : continuation) :
    Forall (fun o => o = Psh_plain) (ks_shapes ksh) ->
    ks_handler ksh = false ->
    cont_rel ksh (Outer k) (Outer k)
  | cont_rel_wrap_u (sh_r sh_k : list pshape) (KS : list flambda_kind)
      (b : bool) (c : cont_value) (wps : list variable)
      (wmd : handler_metadata) (k : continuation) (wargs : list simple)
      (wvars : env) (wconts : cont_env) :
    cont_rel (Kshape sh_k KS true) c (resolve k wconts) ->
    wrap_u_ok sh_r sh_k KS wps wmd wargs ->
    cont_rel (Kshape sh_r KS b) c
      (wrapper_closure wps wmd k wargs wvars wconts)
  | cont_rel_wrap_both (sh_r sh_k : list pshape) (KS : list flambda_kind)
      (b : bool) (cps : list variable) (cmd : handler_metadata)
      (cargs : list simple) (cvars : env) (cconts : cont_env)
      (wps : list variable) (wmd : handler_metadata) (wargs : list simple)
      (wvars : env) (wconts : cont_env) (k : continuation) :
    cont_rel (Kshape sh_k KS true) (resolve k cconts) (resolve k wconts) ->
    wrap_both_ok sh_r sh_k cps cmd cargs wps wmd wargs ->
    GN k (Kshape sh_k KS true) -> ~ NWR k ->
    cont_rel (Kshape sh_r (hm_params_kinds cmd) b)
      (wrapper_closure cps cmd k cargs cvars cconts)
      (wrapper_closure wps wmd k wargs wvars wconts)
  | cont_rel_extra (o o' : pshape) (sh : list pshape)
      (KS : list flambda_kind) (c c' : cont_value)
      (extra extra' : list value) :
    cont_rel (Kshape (o' :: sh) (Value :: KS) true) c c' -> fits o o' ->
    length extra = length KS -> vrel sh extra extra' ->
    cont_rel (Kshape [o] [Value] false) (with_extra_args c extra)
      (with_extra_args c' extra')
  | cont_rel_over (sh : list pshape) (KS : list flambda_kind) (b : bool)
      (cs : code_shape) (remaining : list value) (ra : arity)
      (c c' e e' : cont_value) :
    transport sh [Psh_plain] KS -> KS = [Value] ->
    cont_rel (Kshape (cs_results cs) (cs_result_kinds cs) true) c c' ->
    cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
    ind_targets_r CS OV REM cs ->
    cont_rel (Kshape sh KS b)
      (Over_application remaining ra (cs_result_arity cs) c e)
      (Over_application remaining ra (cs_result_arity cs) c' e')
with conts_rel : finite_map kshape -> cont_env -> cont_env -> Prop :=
  | conts_rel_nil : conts_rel [] [] []
  | conts_rel_cons (k : continuation) (ksh : kshape) (c c' : cont_value)
      (K : finite_map kshape) (conts conts' : cont_env) :
    cont_rel ksh c c' -> conts_rel K conts conts' ->
    conts_rel ((k, ksh) :: K) ((k, c) :: conts) ((k, c') :: conts')
  | conts_rel_never (k : continuation) (c c' : cont_value)
      (K : finite_map kshape) (conts conts' : cont_env) :
    conts_rel K conts conts' ->
    conts_rel ((k, never_ksh) :: K) ((k, c) :: conts) ((k, c') :: conts')
  | conts_rel_never_l (k : continuation) (c : cont_value)
      (K : finite_map kshape) (conts conts' : cont_env) :
    conts_rel K conts conts' ->
    conts_rel ((k, never_ksh) :: K) ((k, c) :: conts) conts'.

Definition related_main (s t : state) : Prop :=
  ∃ K : finite_map kshape,
    uc M dead CS NR RCH OV REM K (state_expr s) (state_expr t)
    ∧ env_rel2 M dead (state_vars s) (state_vars t)
    ∧ conts_rel K (state_conts s) (state_conts t)
    ∧ statics_rel (state_statics s) (state_statics t)
    ∧ state_heap t = state_heap s
    ∧ state_reads s = state_reads t
    ∧ GK K ∧ IE (state_expr s) ∧ FV (state_expr s) K.

Definition related_call (s t : state) : Prop :=
  ∃ (ap ap' : apply_expr) (cs : code_shape),
    state_expr s = Apply ap ∧ state_expr t = Apply ap'
    ∧ call_rel M dead CS RCH OV REM ap ap' cs
    ∧ env_rel2 M dead (state_vars s) (state_vars t)
    ∧ (cont_rel (Kshape (cs_results cs) (cs_result_kinds cs) true)
         (resolve (ap_continuation ap) (state_conts s))
         (resolve (ap_continuation ap') (state_conts t))
       ∨ ∃ id : code_id,
           ap_call_kind ap = Direct id ∧ CS id = Some cs ∧ NR id = true)
    ∧ (∀ extra : list value,
         eval_simples (state_vars s) (exn_extra_simples ap) = Some extra ->
         ∃ extra' : list value,
           eval_simples (state_vars t) (exn_extra_simples ap') = Some extra'
           ∧ cont_rel (Kshape [cs_exn cs] [Value] false)
               (with_extra_args
                  (resolve (ap_exn_continuation ap) (state_conts s)) extra)
               (with_extra_args
                  (resolve (ap_exn_continuation ap') (state_conts t))
                  extra'))
    ∧ statics_rel (state_statics s) (state_statics t)
    ∧ state_heap t = state_heap s
    ∧ state_reads s = state_reads t.

Definition related_pending (s t : state) : Prop :=
  ∃ (ac ac' : apply_cont) (ksh : kshape),
    state_expr s = Apply_cont ac ∧ state_expr t = Apply_cont ac'
    ∧ ac_continuation ac' = ac_continuation ac
    ∧ cont_rel ksh (resolve (ac_continuation ac) (state_conts s))
        (resolve (ac_continuation ac') (state_conts t))
    ∧ (∀ vs : list value,
         eval_simples (state_vars s) (ac_args ac) = Some vs ->
         ∃ vs' : list value,
           eval_simples (state_vars t) (ac_args ac') = Some vs'
           ∧ vrel (ks_shapes ksh) vs vs')
    ∧ statics_rel (state_statics s) (state_statics t)
    ∧ state_heap t = state_heap s
    ∧ state_reads s = state_reads t
    ∧ GN (ac_continuation ac) ksh ∧ ~ NWR (ac_continuation ac).

(* [related_pending] without [GN]: an [Apply_cont] of [related_main] is
   answered as such a state. *)
Definition related_pending0 (s t : state) : Prop :=
  ∃ (ac ac' : apply_cont) (ksh : kshape),
    state_expr s = Apply_cont ac ∧ state_expr t = Apply_cont ac'
    ∧ ac_continuation ac' = ac_continuation ac
    ∧ cont_rel ksh (resolve (ac_continuation ac) (state_conts s))
        (resolve (ac_continuation ac') (state_conts t))
    ∧ (∀ vs : list value,
         eval_simples (state_vars s) (ac_args ac) = Some vs ->
         ∃ vs' : list value,
           eval_simples (state_vars t) (ac_args ac') = Some vs'
           ∧ vrel (ks_shapes ksh) vs vs')
    ∧ statics_rel (state_statics s) (state_statics t)
    ∧ state_heap t = state_heap s
    ∧ state_reads s = state_reads t.

Lemma pending_drop (s t : state) :
  related_pending s t -> related_pending0 s t.
Proof.
  intros (ac & ac' & ksh & H1 & H2 & H3 & H4 & H5 & H6 & H7 & H8 & _ & _).
  exists ac, ac', ksh.
  exact (conj H1 (conj H2 (conj H3 (conj H4 (conj H5 (conj H6
           (conj H7 H8))))))).
Qed.

Definition related2 (s t : state) : Prop :=
  related_main s t ∨ related_call s t ∨ related_pending s t.

(* ======================================================================== *)
(* The shapes of the return continuations                                   *)
(* ======================================================================== *)

Lemma uc_handlers_keys (K : finite_map kshape)
    (hs hs' : list (continuation * continuation_handler))
    (S : finite_map kshape) :
  uc_handlers M dead CS NR RCH OV REM K hs hs' S -> map fst S = map fst hs.
Proof.
  induction 1 as [ | K k sh ps ps' md md' h h' hs hs' S _ _ _ _ _ IH _ ];
    [ reflexivity | ].
  cbn [map fst]. rewrite IH. reflexivity.
Qed.

Lemma GK_cons (K : finite_map kshape) (k : continuation) (ksh : kshape) :
  (∀ id : code_id, ~ RK k id) -> GK K -> GK ((k, ksh) :: K).
Proof.
  intros Hk HK k' ksh' Hl id cs Hr Hcs. rewrite lookup_cons in Hl.
  destruct (Pos.eqb k' k) eqn:E.
  - apply Pos.eqb_eq in E. subst k'. exfalso. exact (Hk id Hr).
  - exact (HK k' ksh' Hl id cs Hr Hcs).
Qed.

Lemma GK_app (K S : finite_map kshape) :
  (∀ (k : continuation) (id : code_id), k ∈ map fst S -> ~ RK k id) ->
  GK K -> GK (S ++ K).
Proof.
  intros Hk HK k ksh Hl. rewrite lookup_app in Hl.
  destruct (lookup k S) as [ksh0 | ] eqn:E.
  - intros id cs Hr. exfalso. apply (Hk k id); [ | exact Hr ].
    apply lookup_in in E. exact (in_map fst _ _ E).
  - exact (HK k ksh Hl).
Qed.

Lemma GK_nil : GK [].
Proof. intros k ksh Hl. discriminate Hl. Qed.

(* The continuations of the body of code. *)
Lemma GK_code (id : code_id) (c : code) (cs : code_shape) :
  code_ok id c -> CS id = Some cs -> GK (code_K_of NR id c cs).
Proof.
  intros (Hret & Hexn & _) Hcs k ksh Hl id' cs' Hr Hcs'.
  assert (Hl' : lookup k [(code_return_continuation c, ret_entry id cs);
                          (code_exn_continuation c,
                           Kshape [cs_exn cs] [Value] false)]
                = Some ksh).
  { rewrite <- Hl. unfold code_K_of, code_K_never, code_K, ret_entry.
    destruct (NR id); reflexivity. }
  clear Hl. rewrite lookup_cons in Hl'.
  destruct (Pos.eqb k (code_return_continuation c)) eqn:E.
  - apply Pos.eqb_eq in E. subst k.
    pose proof (Hret _ Hr) as ->.
    rewrite Hcs in Hcs'. injection Hcs' as <-. injection Hl' as <-.
    reflexivity.
  - rewrite lookup_cons in Hl'.
    destruct (Pos.eqb k (code_exn_continuation c)) eqn:E2.
    + apply Pos.eqb_eq in E2. subst k. exfalso. exact (Hexn id' Hr).
    + discriminate Hl'.
Qed.

(* What a term of the first run binds. *)
Lemma IE_let (x : variable) (kind : flambda_kind) (d : named) (body : expr) :
  IE (Let x kind d body) -> IE body.
Proof. intros H. exact H. Qed.

Lemma IE_static (bindings : list static_binding) (body : expr) :
  IE (Let_static bindings body) ->
  IE body
  ∧ ∀ (id : code_id) (c : code),
      Bind_code id c ∈ bindings -> code_ok id c ∧ IE (code_body c).
Proof.
  intros (Hk & Hc & Hf).
  cbn [handler_conts codes_deep forwards] in Hk, Hc, Hf.
  split; [ split; [ | split ] | ].
  - intros k id Hin. apply Hk. apply in_or_app. right. exact Hin.
  - intros id c Hin. apply Hc. apply in_or_app. right. exact Hin.
  - intros k Hin. apply Hf. apply in_or_app. right. exact Hin.
  - intros id c Hin.
    assert (Hb : incl ((id, c) :: code_codes_deep c)
                   (flat_map binding_codes_deep bindings)).
    { intros x Hx. apply in_flat_map. exists (Bind_code id c).
      split; [ exact Hin | exact Hx ]. }
    split; [ apply Hc; apply in_or_app; left; apply Hb; left;
             reflexivity | split; [ | split ] ].
    + intros k id' Hin'. apply Hk. apply in_or_app. left.
      apply in_flat_map. exists (Bind_code id c). split; [ exact Hin | ].
      destruct c. exact Hin'.
    + intros id' c' Hin'. apply Hc. apply in_or_app. left. apply Hb.
      right. destruct c. exact Hin'.
    + intros k Hin'. apply Hf. apply in_or_app. left.
      apply in_flat_map. exists (Bind_code id c). split; [ exact Hin | ].
      destruct c. exact Hin'.
Qed.

Lemma handler_forwards_body (ps : list variable) (md : handler_metadata)
    (h : expr) :
  incl (forwards h) (handler_forwards (Handler ps md h)).
Proof.
  intros k Hk. destruct h; try exact Hk. destruct Hk.
Qed.

Lemma IE_let_cont (k : continuation) (ps : list variable)
    (md : handler_metadata) (h body : expr) :
  IE (Let_cont_non_recursive k (Handler ps md h) body) ->
  (∀ id : code_id, ~ RK k id) ∧ IE h ∧ IE body.
Proof.
  intros (Hk & Hc & Hf).
  cbn [handler_conts codes_deep forwards handler_handler_conts
       handler_codes_deep] in Hk, Hc, Hf.
  split; [ intros id; apply Hk; left; reflexivity | split; split ].
  - intros k' id Hin. apply Hk. right. apply in_or_app. left. exact Hin.
  - split; [ intros id c Hin; apply Hc; apply in_or_app; left; exact Hin | ].
    intros k' Hin. apply Hf. apply in_or_app. left.
    exact (handler_forwards_body ps md h k' Hin).
  - intros k' id Hin. apply Hk. right. apply in_or_app. right. exact Hin.
  - split; [ intros id c Hin; apply Hc; apply in_or_app; right; exact Hin | ].
    intros k' Hin. apply Hf. apply in_or_app. right. exact Hin.
Qed.

Lemma IE_let_cont_any (k : continuation) (h : continuation_handler)
    (body : expr) :
  IE (Let_cont_non_recursive k h body) ->
  (∀ id : code_id, ~ RK k id) ∧ IE body.
Proof.
  destruct h as [ps md h]. intros H.
  destruct (IE_let_cont k ps md h body H) as (Hk & _ & Hb).
  split; assumption.
Qed.

(* A wrapper does not apply a continuation of [NWR]. *)
Lemma IE_wrap (w : continuation) (ps : list variable)
    (md : handler_metadata) (k : continuation) (args : list simple)
    (body : expr) :
  IE (wrap w ps md k args body) -> ~ NWR k.
Proof.
  intros (_ & _ & Hf). apply Hf. unfold wrap.
  cbn [forwards handler_forwards ac_continuation]. left. reflexivity.
Qed.

Lemma IE_let_cont_rec (handlers : list (continuation * continuation_handler))
    (body : expr) :
  IE (Let_cont_recursive handlers body) -> IR handlers ∧ IE body.
Proof.
  intros (Hk & Hc & Hf).
  cbn [handler_conts codes_deep forwards] in Hk, Hc, Hf.
  split; [ split | split; [ | split ] ].
  - intros k id Hin. apply Hk. apply in_or_app. left. exact Hin.
  - intros k ps md h Hin. split; [ | split ].
    + intros k' id Hin'. apply Hk. apply in_or_app. right.
      apply in_or_app. left. apply in_flat_map.
      exists (k, Handler ps md h). split; [ exact Hin | exact Hin' ].
    + intros id c Hin'. apply Hc. apply in_or_app. left.
      apply in_flat_map. exists (k, Handler ps md h).
      split; [ exact Hin | exact Hin' ].
    + intros k' Hin'. apply Hf. apply in_or_app. left.
      apply in_flat_map. exists (k, Handler ps md h).
      split; [ exact Hin | exact (handler_forwards_body ps md h k' Hin') ].
  - intros k id Hin. apply Hk. apply in_or_app. right. apply in_or_app.
    right. exact Hin.
  - intros id c Hin. apply Hc. apply in_or_app. right. exact Hin.
  - intros k Hin. apply Hf. apply in_or_app. right. exact Hin.
Qed.

Lemma FV_let (x : variable) (kind : flambda_kind) (d : named) (body : expr)
    (K : finite_map kshape) :
  FV (Let x kind d body) K -> FV body K.
Proof. intros H. exact H. Qed.

Lemma FV_static (bindings : list static_binding) (body : expr)
    (K : finite_map kshape) :
  FV (Let_static bindings body) K -> FV body K.
Proof.
  intros H k id Hk. apply H. cbn [free_continuations_of_expr].
  apply in_or_app. right. exact Hk.
Qed.

Lemma FV_cons (e : expr) (K : finite_map kshape) (k : continuation)
    (ksh : kshape) :
  (∀ (k' : continuation) (id : code_id),
     k' ∈ free_continuations_of_expr e -> k' <> k -> RK k' id ->
     lookup k' K <> None) ->
  FV e ((k, ksh) :: K).
Proof.
  intros H k' id Hk Hr. rewrite lookup_cons.
  destruct (Pos.eqb k' k) eqn:E; [ discriminate | ].
  apply Pos.eqb_neq in E. exact (H k' id Hk E Hr).
Qed.

Lemma FV_let_cont (k : continuation) (ps : list variable)
    (md : handler_metadata) (h body : expr) (K : finite_map kshape)
    (ksh : kshape) :
  FV (Let_cont_non_recursive k (Handler ps md h) body) K ->
  FV h K ∧ FV body ((k, ksh) :: K).
Proof.
  intros H. split.
  - intros k' id Hk. apply H. cbn [free_continuations_of_expr
                                  free_continuations_of_handler].
    apply in_or_app. left. exact Hk.
  - apply FV_cons. intros k' id Hk Hne. apply H.
    cbn [free_continuations_of_expr free_continuations_of_handler].
    apply in_or_app. right.
    apply FlambdaReaperUnboxingRefinesProofs.in_without_iff.
    split; [ exact Hk | intros [Heq | []]; exact (Hne (eq_sym Heq)) ].
Qed.

Lemma FV_let_cont_any (k : continuation) (h : continuation_handler)
    (body : expr) (K : finite_map kshape) (ksh : kshape) :
  FV (Let_cont_non_recursive k h body) K -> FV body ((k, ksh) :: K).
Proof.
  destruct h as [ps md h]. intros H.
  exact (proj2 (FV_let_cont k ps md h body K ksh H)).
Qed.

Lemma FV_let_cont_rec (handlers : list (continuation * continuation_handler))
    (body : expr) (K S : finite_map kshape) :
  map fst S = map fst handlers ->
  FV (Let_cont_recursive handlers body) K ->
  FV body (S ++ K) ∧ FVR handlers (S ++ K).
Proof.
  intros Hkeys H.
  assert (Hgen : ∀ (k : continuation) (id : code_id),
            k ∈ flat_map (fun '(_, h) => free_continuations_of_handler h)
                  handlers
                ++ free_continuations_of_expr body ->
            RK k id -> lookup k (S ++ K) <> None).
  { intros k id Hk Hr. rewrite lookup_app.
    destruct (lookup k S) as [ksh | ] eqn:E; [ discriminate | ].
    apply H with (id := id); [ | exact Hr ].
    cbn [free_continuations_of_expr].
    apply FlambdaReaperUnboxingRefinesProofs.in_without_iff.
    split; [ exact Hk | intros Hin ].
    apply lookup_none_not_in in E. rewrite Hkeys in E. exact (E Hin). }
  split.
  - intros k id Hk. apply Hgen. apply in_or_app. right. exact Hk.
  - intros k0 ps md h Hin k id Hk. apply Hgen. apply in_or_app. left.
    apply in_flat_map. exists (k0, Handler ps md h).
    split; [ exact Hin | exact Hk ].
Qed.

Lemma FV_arm (scrutinee : simple) (arms : list (Z * apply_cont)) (i : Z)
    (ac : apply_cont) (K : finite_map kshape) :
  FV (Switch scrutinee arms) K -> find_arm i arms = Some ac ->
  FV (Apply_cont ac) K.
Proof.
  intros H Harm k id Hk. apply H. cbn [free_continuations_of_expr].
  apply in_flat_map. exists (i, ac).
  split; [ exact (FlambdaSemanticsProofs.find_arm_in i arms ac Harm)
         | exact Hk ].
Qed.

Lemma FV_code (id : code_id) (c : code) (cs : code_shape) :
  code_ok id c -> FV (code_body c) (code_K_of NR id c cs).
Proof.
  intros (_ & _ & Hfree) k id' Hk Hr.
  destruct (Hfree k id' Hk Hr) as [-> | ->];
    unfold code_K_of, code_K_never, code_K;
    destruct (NR id); rewrite lookup_cons;
    try (rewrite Pos.eqb_refl; discriminate);
    destruct (Pos.eqb _ _); try discriminate;
    rewrite lookup_cons, Pos.eqb_refl; discriminate.
Qed.

Lemma FVR_nil (K : finite_map kshape) : FVR [] K.
Proof. intros k ps md h []. Qed.

Lemma IR_nil : IR [].
Proof. split; intros; contradiction. Qed.

Lemma IE_leaf (e : expr) :
  (match e with
   | Apply _ | Apply_cont _ | Switch _ _ | Invalid => True
   | _ => False
   end) -> IE e.
Proof.
  intros H. destruct e; try contradiction H;
    (split; [ intros ? ? [] | split; [ intros ? ? [] | intros ? [] ] ]).
Qed.

Lemma GK_rec (KK K S0 : finite_map kshape)
    (rec rec' : list (continuation * continuation_handler)) :
  uc_handlers M dead CS NR RCH OV REM KK rec rec' S0 -> IR rec -> GK K ->
  GK (S0 ++ K).
Proof.
  intros Hrec HIR HK. apply GK_app; [ | exact HK ].
  rewrite (uc_handlers_keys _ _ _ _ Hrec). exact (proj1 HIR).
Qed.

(* ======================================================================== *)
(* Continuations                                                            *)
(* ======================================================================== *)

Lemma resolve_rel2 (K : finite_map kshape) (conts conts' : cont_env)
    (k : continuation) :
  conts_rel K conts conts' ->
  (lookup k K = None ∧ resolve k conts = Outer k
   ∧ resolve k conts' = Outer k)
  ∨ (∃ ksh : kshape,
       lookup k K = Some ksh
       ∧ cont_rel
           ksh (resolve k conts) (resolve k conts'))
  ∨ lookup k K = Some never_ksh.
Proof.
  intros Hrel. unfold resolve.
  induction Hrel as [ | k' sh c c' K conts conts' Hc _ IH
                    | k' c c' K conts conts' _ IH
                    | k' c K conts conts' _ IH]; simpl;
    [ left; split; [ reflexivity | split; reflexivity ] | | | ];
    rewrite ?lookup_cons; destruct (Pos.eqb k k'); try exact IH.
  - right. left. exists sh. split; [ reflexivity | exact Hc ].
  - right. right. reflexivity.
  - right. right. reflexivity.
Qed.

Lemma rec_closures_rel2_from (KK K S S0 : finite_map kshape)
    (all all' hs hs' : list (continuation * continuation_handler))
    (vars vars' : env) (conts conts' : cont_env) :
  KK = S ++ K ->
  uc_handlers M dead CS NR RCH OV REM KK all all' S ->
  uc_handlers M dead CS NR RCH OV REM KK hs hs' S0 ->
  env_rel2 M dead vars vars' -> conts_rel K conts conts' ->
  GK K -> IR all -> FVR all (S ++ K) -> incl hs all ->
  conts_rel (S0 ++ K)
    (map (fun '(k, h) => (k, Closure h vars conts all)) hs ++ conts)
    (map (fun '(k, h) => (k, Closure h vars' conts' all')) hs' ++ conts').
Proof.
  intros HKK Hall Hhs Hvars Hconts HGK HIR HFV Hincl.
  induction Hhs as [ | KK0 k sh ps ps' md md' h h' hs hs' S1 Hps Hmd Hmd' Hh
                       _ IH];
    simpl; [ exact Hconts | ].
  constructor;
    [ | exact (IH HKK Hall (fun x Hx => Hincl x (or_intror Hx))) ].
  subst KK0. econstructor; try eassumption; [ apply transport_refl | | | ].
  - reflexivity.
  - exact (proj2 HIR k (map fst ps) md h (Hincl _ (or_introl eq_refl))).
  - exact (HFV k (map fst ps) md h (Hincl _ (or_introl eq_refl))).
Qed.

Lemma rec_closures_rel2 (K S : finite_map kshape)
    (handlers handlers' : list (continuation * continuation_handler))
    (vars vars' : env) (conts conts' : cont_env) :
  uc_handlers M dead CS NR RCH OV REM (S ++ K) handlers handlers' S ->
  env_rel2 M dead vars vars' -> conts_rel K conts conts' ->
  GK K -> IR handlers -> FVR handlers (S ++ K) ->
  conts_rel (S ++ K) (rec_closures handlers vars conts ++ conts)
    (rec_closures handlers' vars' conts' ++ conts').
Proof.
  intros Hh Hvars Hconts HGK HIR HFV.
  exact (rec_closures_rel2_from (S ++ K) K S S _ _ _ _ vars vars' conts
           conts' eq_refl Hh Hh Hvars Hconts HGK HIR HFV (fun x Hx => Hx)).
Qed.

Lemma lookup_none_keys {A B : Type} (l : list (positive * A))
    (l' : list (positive * B)) (k : positive) :
  map fst l' = map fst l -> lookup k l = None -> lookup k l' = None.
Proof.
  revert l'. induction l as [ | [k0 a] l IH]; intros [ | [k1 b] l'] Hk Hl;
    simpl in Hk; try discriminate Hk; [ reflexivity | ].
  injection Hk as -> Hk. rewrite lookup_cons in Hl. rewrite lookup_cons.
  destruct (Pos.eqb k k0); [ discriminate Hl | exact (IH l' Hk Hl) ].
Qed.

Lemma statics_rel_empty :
  statics_rel empty_static_env empty_static_env.
Proof.
  split; [ reflexivity | split; [ reflexivity | split ] ];
    intros id c Hc; discriminate Hc.
Qed.

Lemma closure_of_values (S S' : static_env) (v : value) :
  static_values S' = static_values S -> closure_of S' v = closure_of S v.
Proof. intros Hv. destruct v; simpl; try reflexivity. rewrite Hv. reflexivity.
Qed.

(* Bindings related, run in related environments, bind related
   statics. *)
Lemma bindings_eval_rel (bs bs' : list static_binding) :
  uc_bindings M dead CS NR RCH OV REM bs bs' ->
  ∀ (vars vars' : env) (S S' S1 : static_env),
    env_rel2 M dead vars vars' -> statics_rel S S' ->
    (∀ (id : code_id) (c : code),
       Bind_code id c ∈ bs -> code_ok id c ∧ IE (code_body c)) ->
    eval_static_bindings vars bs S = Some S1 ->
    ∃ S1' : static_env,
      eval_static_bindings vars' bs' S' = Some S1'
      ∧ statics_rel S1 S1'.
Proof.
  induction 1 as [ | b bs bs' Hb _ IH | id bs bs' _ IH
                 | id c c' cs bs bs' Hframe Hbody _ IH];
    intros vars vars' S S' S1 Hvars (Hval & Hkeys & Hcode & Hsok) Hok
      Heval.
  - simpl in Heval. injection Heval as <-. exists S'.
    split; [ reflexivity | split; [ exact Hval | split; [ | split ] ] ];
      assumption.
  - destruct b as [ | | sym [ | | tag fields | | | ]]; simpl in Hb;
      try discriminate Hb.
    simpl in Heval |- *. rewrite Hval.
    destruct (lookup sym (static_values S)); [ discriminate Heval | ].
    simpl in Heval |- *.
    rewrite <- (plain_simples2_eval M dead vars vars' fields Hvars Hb).
    destruct (eval_simples vars fields) as [vs | ]; [ | discriminate Heval ].
    simpl in Heval |- *.
    refine (IH vars vars' _
              (Static_env (static_code S')
                 ((sym, Static_block tag vs) :: static_values S))
              S1 Hvars _ (fun id c H => Hok id c (or_intror H)) Heval).
    split; [ reflexivity | ].
    split; [ exact Hkeys | split; [ exact Hcode | exact Hsok ] ].
  - simpl in Heval |- *.
    exact (IH vars vars' S S' S1 Hvars
             (conj Hval (conj Hkeys (conj Hcode Hsok)))
             (fun id c H => Hok id c (or_intror H)) Heval).
  - simpl in Heval |- *.
    destruct (lookup id (static_code S)) eqn:Hl; [ discriminate Heval | ].
    rewrite (lookup_none_keys _ _ id Hkeys Hl).
    refine (IH vars vars' _
              (Static_env ((id, c') :: static_code S') (static_values S'))
              S1 Hvars _ (fun id c H => Hok id c (or_intror H)) Heval).
    split; [ exact Hval | split; [ | split ] ].
    + simpl. rewrite Hkeys. reflexivity.
    + intros id0 c0 Hc0. cbn [static_code] in Hc0 |- *.
      rewrite lookup_cons in Hc0. rewrite lookup_cons.
      destruct (Pos.eqb id0 id) eqn:Hid.
      * apply Pos.eqb_eq in Hid. subst id0.
        injection Hc0 as <-. exists c'. split; [ reflexivity | ].
        exists cs. split; assumption.
      * exact (Hcode id0 c0 Hc0).
    + intros id0 c0 Hc0. cbn [static_code] in Hc0.
      rewrite lookup_cons in Hc0.
      destruct (Pos.eqb id0 id) eqn:Hid.
      * apply Pos.eqb_eq in Hid. subst id0.
        injection Hc0 as <-. exact (Hok id c (or_introl eq_refl)).
      * exact (Hsok id0 c0 Hc0).
Qed.

(* What a call finds to call is a value of kind [Value]. *)
Lemma shape_of_call_value (S : static_env) (v : value) (kind : call_kind)
    (vs : list value) (ra rta : arity) (shp : call_shape) :
  shape_of_call S v kind vs ra rta = Some shp -> kind_of_value v = Value.
Proof.
  destruct v; try reflexivity. intros H.
  unfold shape_of_call, shape_of_closure_call in H.
  destruct kind; cbn in H; discriminate H.
Qed.

(* Code that is called runs or is undefined. *)
Lemma call_code_cases (cl : value) (c : code) (vs : list value)
    (ra rta : arity) (r x : cont_value) (S : static_env) (hp : heap)
    (rd : read_record) :
  call_code cl c vs ra rta r x S hp rd = Undefined
  ∨ ∃ s1 : state, call_code cl c vs ra rta r x S hp rd = Step s1.
Proof.
  unfold call_code.
  destruct (binds_statics (code_body c)); [ left; reflexivity | ].
  destruct (negb _); [ left; reflexivity | ].
  destruct (negb (values_of_subkinds _ _ _)); [ left; reflexivity | ].
  destruct (bind_params _ _ _); [ right; eexists; reflexivity | ].
  left; reflexivity.
Qed.

(* A continuation that is no way out is, in the first run, a closure that
   takes values of its kinds. *)
Lemma cont_rel_steps_hp (hp0 : heap) (ksh : kshape) (c c' : cont_value) :
  cont_rel ksh c c' -> ks_handler ksh = true ->
  ∀ (vs : list value) (S : static_env) (rd : read_record),
    match apply_cont_value c vs S hp0 rd with
    | Exit _ _ _ _ => False
    | Step _ => map kind_of_value vs = ks_kinds ksh
    | Undefined => True
    end.
Proof.
  induction 1 as
    [ksh sh0 ps ps' md md' h h' vars vars' K S0 conts conts' rec rec' Hps
       Hfits Hmd Hmd' Hks _ _ _ _
    | ksh k _ Hhandler
    | sh_r sh_k KS b c wps wmd k wargs wvars wconts _ IH _
    | sh_r sh_k KS b cps cmd cargs cvars cconts wps wmd wargs wvars wconts k
        _ _
    | o o' sh KS c c' extra extra' _ _ _ _ _
    | sh KS b cs rem ra c c' e e' _ HKS _ IHc _ _ _];
    intros Hh vs S rd.
  - cbn [apply_cont_value]. rewrite Hmd.
    destruct (kinds_eqb (map kind_of_value vs) (map snd ps)) eqn:Hk;
      [ | exact I ].
    destruct (values_of_subkinds _ vs _); [ | exact I ].
    destruct (bind_params _ _ _); [ | exact I ].
    apply kinds_eqb_eq in Hk. rewrite Hk, Hks. reflexivity.
  - rewrite Hhandler in Hh. discriminate Hh.
  - exact (IH eq_refl vs S rd).
  - unfold wrapper_closure. cbn [apply_cont_value].
    destruct (kinds_eqb (map kind_of_value vs) (hm_params_kinds cmd)) eqn:Hk;
      [ | exact I ].
    destruct (values_of_subkinds _ vs (hm_params_subkinds cmd));
      [ | exact I ].
    destruct (bind_params _ _ _); [ | exact I ].
    apply kinds_eqb_eq in Hk. exact Hk.
  - discriminate Hh.
  - (* What is left of an over-application calls the value returned. *)
    cbn [apply_cont_value ks_kinds].
    destruct vs as [ | v [ | v0 vs]]; try exact I.
    destruct (shape_of_call S v Indirect_unknown_arity rem ra
                (cs_result_arity cs))
      as [shp | ] eqn:Hsh; [ | exact I ].
    assert (Hk : map kind_of_value [v] = KS)
      by (cbn [map]; rewrite (shape_of_call_value _ _ _ _ _ _ _ Hsh), HKS;
          reflexivity).
    destruct shp as [cl cc ws aa | cl cc ws rest aa ra1 | p];
      cbn [run_call].
    + destruct (call_code_cases cl cc ws aa (cs_result_arity cs) c e S
                  hp0 rd)
        as [-> | (s1 & ->)]; [ exact I | exact Hk ].
    + destruct (call_code_cases cl cc ws aa (code_result_arity cc)
                  (Over_application rest ra1 (cs_result_arity cs) c e) e S
                  hp0 rd)
        as [-> | (s1 & ->)]; [ exact I | exact Hk ].
    + specialize (IHc eq_refl [p] S rd).
      destruct (apply_cont_value c [p] S hp0 rd);
        [ exact Hk | exact IHc | exact I ].
Qed.

Lemma cont_rel_steps (ksh : kshape) (c c' : cont_value) :
  cont_rel ksh c c' -> ks_handler ksh = true ->
  ∀ (vs : list value) (S : static_env) (rd : read_record),
    match apply_cont_value c vs S empty_heap rd with
    | Exit _ _ _ _ => False
    | Step _ => map kind_of_value vs = ks_kinds ksh
    | Undefined => True
    end.
Proof.
  exact (cont_rel_steps_hp empty_heap ksh c c').
Qed.

(* A continuation with extra arguments is applied to the values followed
   by them. *)
Lemma apply_with_extra_args (c : cont_value) (extra vs : list value)
    (S : static_env) (hp : heap) (rd : read_record) :
  apply_cont_value (with_extra_args c extra) vs S hp rd
  = apply_cont_value c (vs ++ extra) S hp rd.
Proof.
  destruct extra as [ | w extra]; [ | reflexivity ].
  cbn [with_extra_args]. rewrite app_nil_r. reflexivity.
Qed.

(* The exception, of one shape, followed by the extra arguments. *)
Lemma vrel_one_extra (o : pshape) (sh : list pshape) (v : value)
    (vs' extra extra' : list value) :
  vrel [o] [v] vs' -> vrel sh extra extra' ->
  vrel (o :: sh) (v :: extra) (vs' ++ extra').
Proof.
  intros H He. inversion H; subst;
    match goal with H0 : vrel [] [] _ |- _ => inversion H0; subst end;
    cbn [app]; rewrite ?app_nil_r; constructor; assumption.
Qed.

Lemma eval_simples_len (vars : env) (args : list simple) (vs : list value) :
  eval_simples vars args = Some vs -> length vs = length args.
Proof.
  revert vs. induction args as [ | s args IH]; intros vs Hev; simpl in Hev.
  - injection Hev as <-. reflexivity.
  - destruct (eval_simple vars s); [ | discriminate Hev ].
    destruct (eval_simples vars args) as [ws | ] eqn:Hws;
      [ | discriminate Hev ].
    injection Hev as <-. simpl. rewrite (IH ws eq_refl). reflexivity.
Qed.

Lemma forall2_fits_plain (sh sh' : list pshape) :
  Forall2 fits sh sh' -> Forall (fun o => o = Psh_plain) sh' ->
  Forall (fun o => o = Psh_plain) sh.
Proof.
  induction 1 as [ | a b sh sh' Hab _ IH]; intros Hall; [ constructor | ].
  inversion Hall as [ | b0 l0 Hb Hl]; subst. constructor; [ | exact (IH Hl) ].
  inversion Hab; reflexivity.
Qed.

(* A continuation is related at any shapes that fit its own. *)
Lemma cont_rel_refit_fits (ksh : kshape) (sh_r : list pshape)
    (c c' : cont_value) :
  cont_rel
      ksh c c' -> Forall2 fits sh_r (ks_shapes ksh) ->
  cont_rel
      (Kshape sh_r (ks_kinds ksh) (ks_handler ksh)) c c'.
Proof.
  intros Hc. destruct Hc as
    [ksh sh0 ps ps' md md' h h' vars vars' K S0 conts conts' rec rec' Hps
       Hfits Hmd Hmd' Hks Hhb Hvars Hconts Hrec
    | ksh k Hplain Hhandler
    | sh sh_k KS b0 c wps wmd k wargs wvars wconts Hin Hok
    | sh sh_k KS b0 cps cmd cargs cvars cconts wps wmd wargs wvars wconts k
        Hin Hok Hgn Hnw
    | o o' sh KS c c' extra extra' Hin Hf0 Hl Hve
    | sh KS b0 cs rem ra c c' e e' Htr HKS Hc He Hind];
    intros Hf; cbn [ks_shapes ks_kinds ks_handler] in Hf |- *.
  - apply (cont_rel_closure
             (Kshape sh_r (ks_kinds ksh) (ks_handler ksh)) sh0 ps ps' md md'
             h h' vars vars' K S0 conts conts' rec rec');
      try assumption.
    cbn [ks_shapes ks_kinds].
    exact (transport_trans _ _ _ _ (transport_fits _ _ _ Hf) Hfits).
  - apply cont_rel_outer; [ exact (forall2_fits_plain _ _ Hf Hplain) | ].
    exact Hhandler.
  - eapply cont_rel_wrap_u; [ exact Hin | ].
    split; [ exact (proj1 Hok) | ].
    intros vs vs' Hv Hk. apply (proj2 Hok);
      [ exact (vrel_fits _ _ _ Hv _ Hf) | ].
    exact Hk.
  - eapply cont_rel_wrap_both; [ exact Hin | | exact Hgn | exact Hnw ].
    split.
    { intros S0 vs vs' Hv Hk Hs. apply (proj1 Hok S0 vs vs');
        [ exact (vrel_fits _ _ _ Hv _ Hf) | exact Hk | exact Hs ]. }
    intros vs vs' Hv Hk. apply (proj2 Hok);
      [ exact (vrel_fits _ _ _ Hv _ Hf) | ].
    exact Hk.
  - inversion Hf as [ | o1 o2 l1 l2 Ho Hnil]; subst.
    inversion Hnil; subst.
    exact (cont_rel_extra o1 o' sh KS c c' extra
             extra' Hin (fits_trans _ _ _ Ho Hf0) Hl Hve).
  - apply cont_rel_over; try assumption.
    exact (transport_trans _ _ _ _ (transport_fits _ _ _ Hf) Htr).
Qed.


Abbreviation R := (related2).

(* A handler closure applied to values related at its shapes. *)
Lemma closure_answered_hp (hp0 : heap) (sh sh0 : list pshape)
    (ps ps' : list (variable * flambda_kind)) (md md' : handler_metadata)
    (h h' : expr) (vars vars' : env) (K S0 : finite_map kshape)
    (conts conts' : cont_env)
    (rec rec' : list (continuation * continuation_handler))
    (vs vs' : list value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  params_rel2 M dead sh0 ps ps' -> transport sh sh0 (map snd ps) ->
  hm_params_kinds md = map snd ps -> hm_params_kinds md' = map snd ps' ->
  uc M dead CS NR RCH OV REM (S0 ++ K) h h' -> env_rel2 M dead vars vars' ->
  conts_rel K conts conts' ->
  uc_handlers M dead CS NR RCH OV REM (S0 ++ K) rec rec' S0 ->
  sks_follow2 sh0 (hm_params_subkinds md) (hm_params_subkinds md') ->
  vrel sh vs vs' -> statics_rel S S' ->
  apply_cont_value (Closure (Handler (map fst ps) md h) vars conts rec) vs S
    hp0 rd
  = Step s1 -> GK K -> IE h -> IR rec ->
  FV h (S0 ++ K) -> FVR rec (S0 ++ K) ->
  ∃ t1 : state,
    apply_cont_value (Closure (Handler (map fst ps') md' h') vars' conts' rec')
      vs' S' hp0 rd
    = Step t1
    ∧ related_main s1 t1.
Proof.
  intros Hps Hfits Hmd Hmd' Hh Hvars Hconts Hrec Hsk' Hv Hst Ha HGK HIE HIR
    HFV HFVR.
  cbn [apply_cont_value] in Ha. rewrite Hmd in Ha.
  destruct (kinds_eqb (map kind_of_value vs) (map snd ps)) eqn:Hk;
    [ | discriminate Ha ].
  apply kinds_eqb_eq in Hk.
  destruct (values_of_subkinds _ vs _) eqn:Hsk; [ | discriminate Ha ].
  destruct (bind_params (map fst ps) vs vars) as [hv | ] eqn:Hb;
    [ | discriminate Ha ].
  injection Ha as <-.
  pose proof (Hfits _ _ Hv Hk) as Hv0.
  pose proof (vrel_kinds_params M dead _ _ _ Hv0 ps ps' Hps Hk) as Hk'.
  destruct (bind_vrel M M_distinct dead _ _ _ Hv0 ps ps' vars vars' hv Hps
              Hvars Hb)
    as (hv' & Hb' & Hrel).
  eexists. split.
  - cbn [apply_cont_value]. rewrite Hmd', <- Hk', kinds_eqb_refl.
    rewrite (sks_follow2_statics _ _ _ S S' vs vs' Hsk' (proj1 Hst) Hv0 Hsk),
      Hb'.
    reflexivity.
  - exists (S0 ++ K). cbn [state_expr state_vars state_conts state_statics
                           state_heap state_reads].
    split; [ exact Hh | split; [ exact Hrel | ] ].
    split; [ exact (rec_closures_rel2 K S0 rec rec'
                      vars vars' conts conts' Hrec Hvars Hconts HGK HIR HFVR)
           | ].
    split; [ exact Hst | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ exact (GK_rec _ K S0 rec rec' Hrec HIR HGK) | ].
    split; [ exact HIE | exact HFV ].
Qed.

Lemma closure_answered (sh sh0 : list pshape)
    (ps ps' : list (variable * flambda_kind)) (md md' : handler_metadata)
    (h h' : expr) (vars vars' : env) (K S0 : finite_map kshape)
    (conts conts' : cont_env)
    (rec rec' : list (continuation * continuation_handler))
    (vs vs' : list value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  params_rel2 M dead sh0 ps ps' -> transport sh sh0 (map snd ps) ->
  hm_params_kinds md = map snd ps -> hm_params_kinds md' = map snd ps' ->
  uc M dead CS NR RCH OV REM (S0 ++ K) h h' -> env_rel2 M dead vars vars' ->
  conts_rel K conts conts' ->
  uc_handlers M dead CS NR RCH OV REM (S0 ++ K) rec rec' S0 ->
  sks_follow2 sh0 (hm_params_subkinds md) (hm_params_subkinds md') ->
  vrel sh vs vs' -> statics_rel S S' ->
  apply_cont_value (Closure (Handler (map fst ps) md h) vars conts rec) vs S
    empty_heap rd
  = Step s1 -> GK K -> IE h -> IR rec ->
  FV h (S0 ++ K) -> FVR rec (S0 ++ K) ->
  ∃ t1 : state,
    apply_cont_value (Closure (Handler (map fst ps') md' h') vars' conts' rec')
      vs' S' empty_heap rd
    = Step t1
    ∧ related_main s1 t1.
Proof.
  exact (closure_answered_hp empty_heap sh sh0 ps ps' md md' h h' vars vars'
           K S0 conts conts' rec rec' vs vs' S S' rd s1).
Qed.

Lemma run_one (t t1 : state) : step t = Step t1 -> run 1 t = Step t1.
Proof. intros H. rewrite run_succ, H. reflexivity. Qed.

Lemma resolve_head (k : continuation) (c : cont_value) (conts : cont_env) :
  resolve k ((k, c) :: conts) = c.
Proof. unfold resolve. rewrite lookup_head. reflexivity. Qed.

Lemma resolve_other (k k' : continuation) (c : cont_value)
    (conts : cont_env) :
  k <> k' -> resolve k ((k', c) :: conts) = resolve k conts.
Proof. intros H. unfold resolve. rewrite lookup_other by exact H. reflexivity.
Qed.

(* A continuation that is no way out is related at any shapes that fit
   its own. *)
Lemma cont_rel_refit_gen (ksh : kshape) (sh_r : list pshape) (b : bool)
    (c c' : cont_value) :
  cont_rel ksh c c' -> ks_handler ksh = true ->
  transport sh_r (ks_shapes ksh) (ks_kinds ksh) ->
  cont_rel (Kshape sh_r (ks_kinds ksh) b) c c'.
Proof.
  intros Hc. destruct Hc as
    [ksh sh0 ps ps' md md' h h' vars vars' K S0 conts conts' rec rec' Hps
       Hfits Hmd Hmd' Hks Hhb Hvars Hconts Hrec
    | ksh k _ Hhandler
    | sh sh_k KS b0 c wps wmd k wargs wvars wconts Hin Hok
    | sh sh_k KS b0 cps cmd cargs cvars cconts wps wmd wargs wvars wconts k
        Hin Hok Hgn Hnw
    | o o' sh KS c c' extra extra' Hin Hf0 Hl Hve
    | sh KS b0 cs rem ra c c' e e' Htr HKS Hc He Hind];
    intros Hh Hf; cbn [ks_shapes ks_kinds ks_handler] in Hh, Hf |- *.
  - apply (cont_rel_closure
             (Kshape sh_r (ks_kinds ksh) b) sh0 ps ps' md md' h h' vars vars'
             K S0 conts conts' rec rec');
      try assumption.
    cbn [ks_shapes ks_kinds]. exact (transport_trans _ _ _ _ Hf Hfits).
  - rewrite Hhandler in Hh. discriminate Hh.
  - eapply cont_rel_wrap_u; [ exact Hin | ].
    split; [ exact (proj1 Hok) | ].
    intros vs vs' Hv Hk. apply (proj2 Hok); [ exact (Hf _ _ Hv Hk) | exact
      Hk ].
  - eapply cont_rel_wrap_both; [ exact Hin | | exact Hgn | exact Hnw ].
    split.
    { intros S0 vs vs' Hv Hk Hs. apply (proj1 Hok S0 vs vs'); [ | exact Hk
                                                             | exact Hs ].
      apply Hf; [ exact Hv | apply kinds_eqb_eq; exact Hk ]. }
    intros vs vs' Hv Hk. apply (proj2 Hok); [ | exact Hk ].
    apply Hf; [ exact Hv | apply kinds_eqb_eq; exact Hk ].
  - discriminate Hh.
  - apply cont_rel_over; try assumption.
    exact (transport_trans _ _ _ _ Hf Htr).
Qed.

Lemma cont_rel_refit (sh sh_r : list pshape) (KS : list flambda_kind)
    (b : bool) (c c' : cont_value) :
  cont_rel
      (Kshape sh KS true) c c' -> transport sh_r sh KS ->
  cont_rel (Kshape sh_r KS b) c c'.
Proof.
  intros Hc Hf. exact (cont_rel_refit_gen _ sh_r b c c' Hc eq_refl Hf).
Qed.

(* What the first run comes to, answered by the second: an exit by the
   same exit, a step by steps to a related state. *)
Definition answers (r r' : step_result) : Prop :=
  match r with
  | Undefined => True
  | Exit k ws hp _ => ∃ rd1' : read_record, r' = Exit k ws hp rd1'
  | Step s1 =>
    ∃ (t0 : state) (n : nat) (t1 : state),
      r' = Step t0 ∧ run n t0 = Step t1 ∧ R s1 t1
  end.

Lemma vrel_plain_refl (sh : list pshape) (vs : list value) :
  Forall (fun o => o = Psh_plain) sh -> vrel sh vs vs.
Proof.
  intros Hall. revert vs. induction Hall as [ | o sh Ho _ IH];
    intros [ | v vs]; subst; constructor; auto.
Qed.

Lemma vrel_no_unboxed_refl (sh : list pshape) (vs : list value) :
  no_unboxed sh -> vrel sh vs vs.
Proof.
  revert vs. induction sh as [ | o sh IH]; intros [ | v vs] Hnu;
    [ constructor | constructor | constructor | ].
  assert (Hnu' : no_unboxed sh)
    by (intros fields Hin; exact (Hnu fields (or_intror Hin))).
  destruct o as [ | kind | fields].
  - constructor. exact (IH vs Hnu').
  - constructor; [ left; reflexivity | exact (IH vs Hnu') ].
  - exfalso. exact (Hnu fields (or_introl eq_refl)).
Qed.

(* A call whose callee is a partial application calls its closure with
   the arguments it holds; in both runs, as the statics agree on
   closures. *)
Lemma shape_of_call_cases (S S' : static_env) (v : value)
    (kind : call_kind) (vs : list value) (ra rta : arity) :
  shape_of_call S v kind vs ra rta = None
  ∨ ∃ (cl : value) (kind0 : call_kind) (vs0 : list value) (ra0 : arity),
      shape_of_call S v kind vs ra rta
      = shape_of_closure_call S cl kind0 vs0 ra0 rta
      ∧ shape_of_call S' v kind vs ra rta
        = shape_of_closure_call S' cl kind0 vs0 ra0 rta.
Proof.
  unfold shape_of_call. destruct kind as [id | | code_ids].
  - right. exists v, (Direct id), vs, ra.
    destruct (partial_application_of v) as [[[cl applied] aa] | ];
      split; reflexivity.
  - destruct (partial_application_of v) as [[[cl applied] aa] | ].
    + destruct ra as [ | a ra]; [ left; reflexivity | ].
      destruct (kinds_eqb _ _); [ | left; reflexivity ].
      right. eexists _, _, _, _. split; reflexivity.
    + right. exists v, Indirect_unknown_arity, vs, ra. split; reflexivity.
  - right. exists v, (Indirect_known_arity code_ids), vs, ra.
    destruct (partial_application_of v) as [[[cl applied] aa] | ];
      split; reflexivity.
Qed.

(* Code of the same arities is called alike. *)
Lemma shape_code_swap (cl : value) (c c' : code) (vs : list value)
    (ra rta : arity) :
  code_params_arity c' = code_params_arity c ->
  code_result_arity c' = code_result_arity c ->
  code_is_tupled c' = code_is_tupled c ->
  shape_of_code_call cl c' vs ra rta
  = match shape_of_code_call cl c vs ra rta with
    | Some (Full_call cl0 _ vs0 aa) => Some (Full_call cl0 c' vs0 aa)
    | Some (Over_call cl0 _ vs0 rest aa ra0) =>
      Some (Over_call cl0 c' vs0 rest aa ra0)
    | other => other
    end.
Proof.
  intros Hp Hr Ht. unfold shape_of_code_call. cbv zeta. rewrite Hp, Hr, Ht.
  destruct (Nat.eqb _ _); [ reflexivity | ].
  destruct (negb _); [ reflexivity | ].
  destruct (Nat.ltb _ _); [ reflexivity | ].
  destruct (code_is_tupled c); reflexivity.
Qed.

Lemma shape_full_code (cl : value) (c : code) (vs : list value)
    (ra rta : arity) (cl0 : value) (c0 : code) (vs0 : list value)
    (aa : arity) :
  shape_of_code_call cl c vs ra rta = Some (Full_call cl0 c0 vs0 aa) ->
  c0 = c.
Proof.
  unfold shape_of_code_call. cbv zeta.
  destruct (Nat.eqb _ _);
    [ intros H; injection H; intros; subst; reflexivity | ].
  destruct (negb _); [ intros H; discriminate H | ].
  destruct (Nat.ltb _ _); [ intros H; discriminate H | ].
  destruct (code_is_tupled c); intros H; discriminate H.
Qed.

Lemma shape_over_code (cl : value) (c : code) (vs : list value)
    (ra rta : arity) (cl0 : value) (c0 : code) (vs0 rest : list value)
    (aa ra0 : arity) :
  shape_of_code_call cl c vs ra rta
  = Some (Over_call cl0 c0 vs0 rest aa ra0) ->
  c0 = c ∧ code_result_arity c = [Singleton Value].
Proof.
  unfold shape_of_code_call. cbv zeta.
  destruct (Nat.eqb _ _); [ intros H; discriminate H | ].
  destruct (negb _) eqn:Htest; [ intros H; discriminate H | ].
  destruct (Nat.ltb (length (code_params_arity c)) (length ra)) eqn:Hlt;
    [ | destruct (code_is_tupled c); intros H; discriminate H ].
  intros H. injection H as _ Hc0 _ _ _ _.
  split; [ symmetry; exact Hc0 | ].
  apply negb_false_iff, andb_true_iff in Htest as [_ Htest].
  unfold partial_or_over_application in Htest. cbv zeta in Htest.
  rewrite Hlt in Htest.
  apply andb_true_iff in Htest as [_ Htest].
  destruct (code_result_arity c) as [ | [k | comps] [ | a rest']];
    cbn in Htest; try discriminate Htest.
  all: destruct k; cbn in Htest; try discriminate Htest.
  reflexivity.
Qed.

(* Code that keeps its calling convention, called alike in both runs, with
   the same arguments: its body is entered in related states. *)
Lemma call_code_same_hp (hp0 : heap) (id : code_id) (c c' : code)
    (cs' : code_shape) (cl : value) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  code_frame M dead CS id c c' cs' ->
  uc M dead CS NR RCH OV REM
      (code_K_of NR id c cs') (code_body c) (code_body c') ->
  cs_keeps cs' = true -> Forall (fun o => o = Psh_plain) (cs_params cs') ->
  (rta = code_result_arity c ->
   cont_rel
       (Kshape (cs_results cs') (cs_result_kinds cs')
     true) r
     r') ->
  cont_rel (Kshape [cs_exn cs'] [Value] false) x x' ->
  statics_rel S S' ->
  call_code cl c vs ra rta r x S hp0 rd = Step s1 ->
  lookup id (static_code S) = Some c ->
  ∃ t1 : state,
    call_code cl c' vs ra rta r' x' S' hp0 rd = Step t1
    ∧ related_main s1 t1.
Proof.
  intros Hframe Hbody Hkeeps Hppl Hr Hx Hst Hcall Hlc.
  destruct (proj2 (proj2 (proj2 Hst)) id c Hlc) as [Hok HIE].
  destruct Hframe as (Hcs' & Hpa & Hra' & Hlenc & Hkeepa & Htup & Htup' & Hmc
                      & Hmcf & Hmcv & Hret_eq & Hexn_eq' & Hbs & Hsk' & sh & pk
                      & pk' & Hpk & Hpk' & Hps & Hfits).
  destruct (Hkeepa Hkeeps) as [Hpa1 Hra1].
  unfold call_code in Hcall |- *.
  destruct (binds_statics (code_body c)) eqn:Hbc; [ discriminate Hcall | ].
  rewrite (impl_false _ _ Hbs eq_refl).
  rewrite Hpa, Hra', <- Hpa1, <- Hra1.
  destruct (negb
              (kinds_eqb (map kind_of_value vs) (unarize ra)
               && kinds_per_parameter_eqb (unarize_per_parameter ra)
                    (unarize_per_parameter (code_params_arity c))
               && arity_eqb rta (code_result_arity c)))
    eqn:Htest; [ discriminate Hcall | ].
  apply negb_false_iff, andb_true_iff in Htest as [_ Hrta].
  apply arity_eqb_eq in Hrta.
  destruct (values_of_subkinds S vs (code_params_subkinds c)) eqn:Hsk;
    cbn [negb] in Hcall; [ | discriminate Hcall ].
  rewrite (sks_follow2_statics _ _ _ S S' vs vs Hsk' (proj1 Hst)
             (vrel_plain_refl _ vs Hppl) Hsk).
  cbn [negb].
  rewrite Hpk in Hcall. rewrite Hpk', Hmc.
  destruct (bind_params (map fst pk) vs [(code_my_closure c, cl)])
    as [hv | ] eqn:Hb; [ | discriminate Hcall ].
  injection Hcall as <-.
  assert (Henv0 : env_rel2 M dead [(code_my_closure c, cl)]
                    [(code_my_closure c, cl)])
    by exact (env_rel2_bind_same M dead [] [] _ cl (env_rel2_empty M dead)
                Hmcf Hmcv).
  destruct (bind_vrel M M_distinct dead _ _ _
              (vrel_fits _ _ _ (vrel_plain_refl _ vs Hppl) _ Hfits)
              pk pk' _ _ hv Hps Henv0 Hb)
    as (hv' & Hb' & Hrel).
  rewrite Hb'. eexists. split; [ reflexivity | ].
  exists (code_K_of NR id c cs').
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads].
  split; [ exact Hbody | ].
  split; [ exact Hrel | ].
  split; [ | split; [ exact Hst | ] ].
  2: { split; [ reflexivity | split; [ reflexivity | ] ].
       split; [ exact (GK_code id c cs' Hok Hcs') | ].
       split; [ exact HIE | exact (FV_code id c cs' Hok) ]. }
  rewrite Hret_eq, Hexn_eq'. unfold code_K_of, code_K_never, code_K.
  destruct (NR id); [ apply conts_rel_never | apply conts_rel_cons;
                                             [ exact (Hr Hrta) | ] ];
    (constructor; [ exact Hx | constructor ]).
Qed.

Lemma call_code_same (id : code_id) (c c' : code) (cs' : code_shape)
    (cl : value) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  code_frame M dead CS id c c' cs' ->
  uc M dead CS NR RCH OV REM
      (code_K_of NR id c cs') (code_body c) (code_body c') ->
  cs_keeps cs' = true -> Forall (fun o => o = Psh_plain) (cs_params cs') ->
  (rta = code_result_arity c ->
   cont_rel
       (Kshape (cs_results cs') (cs_result_kinds cs')
     true) r
     r') ->
  cont_rel (Kshape [cs_exn cs'] [Value] false) x x' ->
  statics_rel S S' ->
  call_code cl c vs ra rta r x S empty_heap rd = Step s1 ->
  lookup id (static_code S) = Some c ->
  ∃ t1 : state,
    call_code cl c' vs ra rta r' x' S' empty_heap rd = Step t1
    ∧ related_main s1 t1.
Proof.
  exact (call_code_same_hp empty_heap id c c' cs' cl vs ra rta r r' x x' S S' rd
           s1).
Qed.

Lemma call_code_no_exit (cl : value) (c : code) (vs : list value)
    (ra rta : arity) (r x : cont_value) (S : static_env) (hp : heap)
    (rd : read_record) (k : continuation) (ws : list value) (hp1 : heap)
    (rd1 : read_record) :
  call_code cl c vs ra rta r x S hp rd <> Exit k ws hp1 rd1.
Proof.
  destruct (call_code_cases cl c vs ra rta r x S hp rd) as [-> | (s1 & ->)];
    discriminate.
Qed.

(* [ind_targets_o] is [ind_targets] where every code may be
   over-applied. *)
Lemma ind_targets_o_of (cs : code_shape) :
  ind_targets CS cs -> ind_targets_o CS OV cs.
Proof.
  intros (Hcomp & Hpl & Hnu & Hrk).
  split; [ split; [ | exact (conj Hpl (conj Hnu Hrk)) ] | ].
  - intros id cs' Hcs'.
    destruct (Hcomp id cs' Hcs') as (H1 & H2 & H3 & H4 & H5 & _).
    exact (conj H1 (conj H2 (conj H3 (conj H4 H5)))).
  - intros id cs' Hcs' _.
    exact (proj2 (proj2 (proj2 (proj2 (proj2 (Hcomp id cs' Hcs')))))).
Qed.

(* [ind_targets_o] and [ind_targets_fo] ask of the code of [REM] what
   [ind_targets_r] does. *)
Lemma ind_targets_o_r (cs : code_shape) :
  ind_targets_o CS OV cs -> ind_targets_r CS OV REM cs.
Proof.
  intros ((Hcomp & Hpl & Hnu & Hrk) & Hplain).
  refine (conj _ (conj Hpl (conj Hnu Hrk))).
  intros id cs' _ Hcs'.
  exact (conj (Hcomp id cs' Hcs') (Hplain id cs' Hcs')).
Qed.

Lemma ind_targets_fo_r (callee : simple) (cs : code_shape) :
  ind_targets_fo CS RCH OV REM callee cs -> ind_targets_r CS OV REM cs.
Proof.
  intros ((f & _ & Hcomp) & Hpl & Hnu & Hrk).
  refine (conj _ (conj Hpl (conj Hnu Hrk))).
  intros id cs' Hrem Hcs'. exact (Hcomp id cs' (or_intror Hrem) Hcs').
Qed.

(* The closure of an over-application is the closure called. *)
Lemma over_call_closure (S : static_env) (cl : value) (kind : call_kind)
    (vs : list value) (ra rta : arity) (cl0 : value) (c0 : code)
    (ws rest : list value) (aa ra1 : arity) :
  shape_of_closure_call S cl kind vs ra rta
  = Some (Over_call cl0 c0 ws rest aa ra1) ->
  cl0 = cl.
Proof.
  intros H.
  destruct (shape_of_closure_call_cases _ _ _ _ _ _ _ H)
    as (_ & _ & c & vs' & aa' & _ & _ & _ & _ & Hcall).
  destruct (shape_of_code_call_cases _ _ _ _ _ _ Hcall)
    as [[_ E] | [(_ & _ & _ & E) | (_ & _ & _ & _ & E)]]; congruence.
Qed.

(* [closure_call_answered_g], the code of the closure called alone fitting
   the shape [cs]. A call of a closure whose code is not known, made at the
   shape [cs], with the same arguments in both runs. Its code keeps its calling
   convention: a full call enters it in related states, the continuation
   of the call taking its results; an over-application enters it, with
   what is left of the over-application taking its one plain result, of
   the shape [ind_targets_o]; a partial application goes where the call
   returns. *)
Lemma closure_call_answered_r_hp (hp0 : heap) (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ (called : code_id) (slots : list (value_slot * value))
     (cs' : code_shape),
     closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
     ind_compat_w cs' cs) ->
  no_unboxed (cs_results cs) ->
  cs_result_kinds cs = unarize (cs_result_arity cs) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     ind_targets_r CS OV REM cs
     ∧ ∀ (called : code_id) (slots : list (value_slot * value))
         (cs' : code_shape),
         closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
         cs_result_arity cs' = [Singleton Value] ->
         cs_results cs' = [Psh_plain]) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hcomp Hnu Hrk Hovt Hc He Hans Hst. revert Hovt Hans.
  pose proof Hst as (Hval & Hkeys & Hcode & Hsok).
  unfold shape_of_closure_call. cbv zeta.
  rewrite (closure_of_values S S' cl Hval).
  destruct (closure_of S cl) as [[called slots] | ] eqn:Hclo;
    [ | intros _ _; exact I ].
  (* The tests of a call of known arity read the same code in both. *)
  assert (Hkf : known_arity_full S' called ra0
                = known_arity_full S called ra0).
  { unfold known_arity_full.
    destruct (lookup called (static_code S)) as [cc | ] eqn:Hcc.
    - destruct (Hcode called cc Hcc) as (cc' & Hcc' & cs' & Hframe & _).
      rewrite Hcc'.
      destruct Hframe as (_ & Hpa' & _ & Hlen & _ & Htup1 & Htup1' & _).
      destruct ra0 as [ | a0 ra0]; [ reflexivity | ]. cbv beta iota.
      rewrite Htup1, Htup1', Hpa', Hlen. reflexivity.
    - rewrite (lookup_none_keys _ _ called Hkeys Hcc). reflexivity. }
  rewrite Hkf.
  destruct (match kind0 with
            | Direct named => Pos.eqb called named
            | Indirect_unknown_arity => true
            | Indirect_known_arity code_ids =>
              code_ids_allow code_ids called
              && known_arity_full S called ra0
            end); [ | intros _ _; exact I ].
  destruct (lookup called (static_code S)) as [cc | ] eqn:Hcc;
    [ | intros _ _; exact I ].
  destruct (Hcode called cc Hcc) as (cc' & Hcc' & cs' & Hframe & Hbody).
  rewrite Hcc'.
  pose proof Hframe as (Hcs' & Hpa & Hra' & _ & Hkeepa & Htup & Htup' & _).
  destruct (Hcomp called slots cs' eq_refl Hcs')
    as (Hkeeps & Hppl & Hrk' & Hexf & Hresf).
  destruct (Hkeepa Hkeeps) as [Hpa1 Hra1].
  unfold arguments_for_code. rewrite Htup, Htup'. cbn beta iota.
  rewrite (shape_code_swap cl cc cc' vs0 ra0 (cs_result_arity cs))
    by congruence.
  assert (Hx : cont_rel
                 (Kshape [cs_exn cs'] [Value] false) e e')
    by exact (cont_rel_refit_fits _ [cs_exn cs'] e e'
                He (Forall2_cons _ _ Hexf (Forall2_nil _))).
  destruct (shape_of_code_call cl cc vs0 ra0 (cs_result_arity cs))
    as [[cl0 c0 ws aa | cl0 c0 ws rest aa ra1 | p] | ] eqn:Hshape;
    intros Hovt Hans; [ | | | exact I ].
  - (* A full call. *)
    rewrite (shape_full_code _ _ _ _ _ _ _ _ _ Hshape). cbn [run_call].
    destruct (call_code cl0 cc ws aa (cs_result_arity cs) c e S hp0 rd)
      as [s1 | k ws1 hp1 rd1 | ] eqn:Hcall;
      [ | destruct (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hcall)
        | exact I ].
    destruct (call_code_same_hp hp0 called cc cc' cs' cl0 ws aa
                (cs_result_arity cs) c c' e e' S S' rd s1 Hframe Hbody Hkeeps
                Hppl)
      as (t1 & Ht1 & Hrel);
      [ | exact Hx | exact Hst | exact Hcall | exact Hcc | ].
    + intros Heq.
      assert (Hres : cs_result_arity cs' = cs_result_arity cs)
        by congruence.
      rewrite Hrk', Hres, <- Hrk.
      exact (cont_rel_refit _ _ _ true c c' Hc
               (transport_fits _ _ _ (Hresf Hres))).
    + exists t1, 0, t1. split; [ exact Ht1 | split; [ reflexivity | ] ].
      left. exact Hrel.
  - (* An over-application. *)
    destruct (Hovt _ _ _ _ _ _ eq_refl) as [Hind' Hplain].
    pose proof (Hplain called slots cs' eq_refl Hcs') as Hover.
    destruct (shape_over_code _ _ _ _ _ _ _ _ _ _ _ Hshape) as [-> Hone].
    cbn [run_call]. rewrite Hra', <- Hra1.
    destruct (call_code cl0 cc ws aa (code_result_arity cc)
                (Over_application rest ra1 (cs_result_arity cs) c e) e S
                hp0 rd)
      as [s1 | k ws1 hp1 rd1 | ] eqn:Hcall;
      [ | destruct (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hcall)
        | exact I ].
    destruct (call_code_same_hp hp0 called cc cc' cs' cl0 ws aa
                (code_result_arity cc)
                (Over_application rest ra1 (cs_result_arity cs) c e)
                (Over_application rest ra1 (cs_result_arity cs) c' e') e e' S
                S' rd s1 Hframe Hbody Hkeeps Hppl)
      as (t1 & Ht1 & Hrel);
      [ | exact Hx | exact Hst | exact Hcall | exact Hcc | ].
    + intros _.
      assert (Hres : cs_result_arity cs' = [Singleton Value]) by congruence.
      rewrite (Hover Hres), Hrk', Hres.
      apply cont_rel_over; try assumption; [ apply transport_refl | ].
      reflexivity.
    + exists t1, 0, t1. split; [ exact Ht1 | split; [ reflexivity | ] ].
      left. exact Hrel.
  - (* A partial application. *)
    cbn [run_call].
    exact (Hans p eq_refl).
Qed.

Lemma closure_call_answered_r (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ (called : code_id) (slots : list (value_slot * value))
     (cs' : code_shape),
     closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
     ind_compat_w cs' cs) ->
  no_unboxed (cs_results cs) ->
  cs_result_kinds cs = unarize (cs_result_arity cs) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     ind_targets_r CS OV REM cs
     ∧ ∀ (called : code_id) (slots : list (value_slot * value))
         (cs' : code_shape),
         closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
         cs_result_arity cs' = [Singleton Value] ->
         cs_results cs' = [Psh_plain]) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (closure_call_answered_r_hp empty_heap cs cl kind0 vs0 ra0 c c' e e'
           S S' rd).
Qed.

(* A call of a closure whose code is not known, made at the shape [cs],
   every code fitting it. *)
Lemma closure_call_answered_g_hp (hp0 : heap) (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets_w CS cs ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     ind_targets CS cs) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros (Hcomp & _ & Hnu & Hrk) Hovt.
  apply (closure_call_answered_r_hp hp0); try assumption.
  - intros called slots cs' _ Hcs'. exact (Hcomp called cs' Hcs').
  - intros cl0 c0 ws rest aa ra1 Hov.
    pose proof (Hovt _ _ _ _ _ _ Hov) as Hind.
    split; [ exact (ind_targets_o_r cs (ind_targets_o_of cs Hind)) | ].
    intros called slots cs' _ Hcs'.
    exact (proj2 (proj2 (proj2 (proj2 (proj2 (proj1 Hind called cs'
                                                 Hcs')))))).
Qed.

Lemma closure_call_answered_g (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets_w CS cs ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     ind_targets CS cs) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (closure_call_answered_g_hp empty_heap cs cl kind0 vs0 ra0 c c' e e'
           S S' rd).
Qed.

Lemma ind_targets_w_of (cs : code_shape) :
  ind_targets CS cs -> ind_targets_w CS cs.
Proof.
  intros (Hcomp & Hpl & Hnu & Hrk).
  split; [ | exact (conj Hpl (conj Hnu Hrk)) ].
  intros id cs' Hcs'.
  destruct (Hcomp id cs' Hcs') as (H1 & H2 & H3 & H4 & H5 & _).
  exact (conj H1 (conj H2 (conj H3 (conj H4 H5)))).
Qed.

Lemma ind_targets_k_of (kind : call_kind) (cs : code_shape) :
  ind_targets CS cs -> ind_targets_k CS kind cs.
Proof.
  intros Hind. unfold ind_targets_k.
  destruct (known_arity_kind kind); [ exact (ind_targets_w_of cs Hind) | ].
  exact Hind.
Qed.

Lemma ind_targets_k_w (kind : call_kind) (cs : code_shape) :
  ind_targets_k CS kind cs -> ind_targets_w CS cs.
Proof.
  unfold ind_targets_k. destruct (known_arity_kind kind); [ exact id | ].
  exact (ind_targets_w_of cs).
Qed.

Lemma closure_call_answered_hp (hp0 : heap) (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets CS cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hind.
  exact (closure_call_answered_g_hp hp0 cs cl kind0 vs0 ra0 c c' e e' S S' rd
           (ind_targets_w_of cs Hind) (fun _ _ _ _ _ _ _ => Hind)).
Qed.

Lemma closure_call_answered (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets CS cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (closure_call_answered_hp empty_heap cs cl kind0 vs0 ra0 c c' e e' S S'
           rd).
Qed.

(* A call of known arity is never an over-application. *)
Lemma known_arity_no_over (S : static_env) (v : value)
    (ids : option (list code_id)) (vs : list value) (ra rta : arity)
    (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity) :
  shape_of_closure_call S v (Indirect_known_arity ids) vs ra rta
  <> Some (Over_call cl0 c0 ws rest aa ra1).
Proof.
  unfold shape_of_closure_call. cbv zeta.
  destruct (closure_of S v) as [[called slots] | ]; [ | discriminate ].
  unfold known_arity_full.
  destruct ra as [ | a ra']; [ rewrite andb_false_r; discriminate | ].
  destruct (lookup called (static_code S)) as [c | ] eqn:Hc;
    [ | rewrite andb_false_r; discriminate ].
  destruct (code_ids_allow ids called); [ | discriminate ].
  destruct (negb (code_is_tupled c)) eqn:Ht; [ | discriminate ].
  destruct (Nat.eqb (length (a :: ra')) (length (code_params_arity c)))
    eqn:Hl; [ | discriminate ].
  cbn [andb]. unfold arguments_for_code.
  apply negb_true_iff in Ht. rewrite Ht. cbn beta iota.
  unfold shape_of_code_call. rewrite Hl. discriminate.
Qed.

(* A call whose code is not known, made at the shape [cs]. *)
Lemma ind_call_answered_hp (hp0 : heap) (cs : code_shape) (kind : call_kind)
    (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets CS cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hind Hc He Hans Hst. revert Hans.
  destruct (shape_of_call_cases S S' v kind vs ra (cs_result_arity cs))
    as [Hn | (cl & kind0 & vs0 & ra0 & H1 & H2)];
    [ rewrite Hn; intros _; exact I | ].
  rewrite H1, H2. intros Hans.
  exact (closure_call_answered_hp hp0 cs cl kind0 vs0 ra0 c c' e e' S S' rd
           Hind Hc He Hans Hst).
Qed.

Lemma ind_call_answered (cs : code_shape) (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets CS cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_hp empty_heap cs kind v vs ra c c' e e' S S' rd).
Qed.

(* The same, at the shape that the kind of the call asks. *)
Lemma ind_call_answered_k_hp (hp0 : heap) (cs : code_shape)
    (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_k CS kind cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hind. unfold ind_targets_k in Hind.
  destruct (known_arity_kind kind) eqn:Hk;
    [ | exact (ind_call_answered_hp hp0 cs kind v vs ra c c' e e' S S' rd
                 Hind) ].
  destruct kind as [id | | ids]; try discriminate Hk.
  assert (Hsc : ∀ S0 : static_env,
            shape_of_call S0 v (Indirect_known_arity ids) vs ra
              (cs_result_arity cs)
            = shape_of_closure_call S0 v (Indirect_known_arity ids) vs ra
                (cs_result_arity cs))
    by (intros S0; unfold shape_of_call;
        destruct (partial_application_of v) as [[[? ?] ?] | ]; reflexivity).
  rewrite !Hsc.
  apply (closure_call_answered_g_hp hp0 cs v (Indirect_known_arity ids) vs ra);
    [ exact Hind | ].
  intros cl0 c0 ws rest aa ra1 Hov. exfalso.
  exact (known_arity_no_over S v ids vs ra _ cl0 c0 ws rest aa ra1 Hov).
Qed.

Lemma ind_call_answered_k (cs : code_shape) (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_k CS kind cs ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_k_hp empty_heap cs kind v vs ra c c' e e' S S' rd).
Qed.

(* A call with one group of arguments, at the shape [ind_targets_1], of a
   value whose partial applications the machine made. *)
Lemma ind_call_answered_1_hp (hp0 : heap) (cs : code_shape)
    (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_1 CS cs -> ra = cs_params_arity cs -> pa_ok S v ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros (Hone & Hind & Hpar) Hra Hv Hc He Hans Hst.
  rewrite <- Hra in Hone.
  destruct ra as [ | g [ | g' ra']]; try discriminate Hone.
  assert (Hcodes :
    ∀ (id : code_id) (cc : code),
      lookup id (static_code S) = Some cc ->
      code_is_tupled cc = false ∧ code_params_arity cc <> []).
  { intros id cc Hcc. pose proof Hst as (_ & _ & Hcode & _).
    destruct (Hcode id cc Hcc) as (cc' & _ & cs' & Hframe & _).
    destruct Hframe as (Hcs' & _ & _ & Hlen & _ & Htup & _).
    split; [ exact Htup | intros Hnil ].
    apply (Hpar id cs' Hcs'). rewrite Hnil in Hlen.
    destruct (cs_params_arity cs'); [ reflexivity | discriminate Hlen ]. }
  revert Hans.
  destruct (shape_of_call_cases S S' v kind vs [g] (cs_result_arity cs))
    as [Hn | (cl & kind0 & vs0 & ra0 & H1 & H2)];
    [ rewrite Hn; intros _; exact I | ].
  rewrite H1, H2. intros Hans.
  apply (closure_call_answered_g_hp hp0 cs cl kind0 vs0 ra0); try assumption.
  intros cl0 c0 ws rest aa ra1 Hov. exfalso. rewrite <- H1 in Hov.
  exact (one_group_no_over S v kind vs g _ cl0 c0 ws rest aa ra1 Hv Hcodes
           Hov).
Qed.

Lemma ind_call_answered_1 (cs : code_shape) (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_1 CS cs -> ra = cs_params_arity cs -> pa_ok S v ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_1_hp empty_heap cs kind v vs ra c c' e e' S S' rd).
Qed.

(* A closure of code that has a parameter, called with one group of
   arguments, is not over-applied. *)
Lemma closure_one_no_over (S : static_env) (cl : value) (kind : call_kind)
    (vs : list value) (g : arity_component) (rta : arity) (cl0 : value)
    (c0 : code) (ws rest : list value) (aa ra1 : arity) :
  (∀ (called : code_id) (slots : list (value_slot * value)) (c : code),
     closure_of S cl = Some (called, slots) ->
     lookup called (static_code S) = Some c ->
     code_is_tupled c = false ∧ code_params_arity c <> []) ->
  shape_of_closure_call S cl kind vs [g] rta
  <> Some (Over_call cl0 c0 ws rest aa ra1).
Proof.
  intros Hcodes H.
  destruct (shape_of_closure_call_cases _ _ _ _ _ _ _ H)
    as (called & slots & c & vs' & aa' & Hcl & Hc & _ & Hargs & Hcall).
  destruct (Hcodes called slots c Hcl Hc) as [Htup Hne].
  unfold arguments_for_code in Hargs. rewrite Htup in Hargs.
  injection Hargs as <- <-.
  destruct (shape_of_code_call_cases _ _ _ _ _ _ Hcall)
    as [[_ E] | [(Hlt & _ & _ & _) | (_ & _ & _ & _ & E)]];
    try discriminate E.
  cbn [length] in Hlt.
  destruct (code_params_arity c); [ exact (Hne eq_refl) | ].
  cbn [length] in Hlt. lia.
Qed.

(* The closure of a partial application that the machine made, called
   with one group of arguments more, is not over-applied. *)
Lemma partial_one_no_over (S : static_env) (cl : value)
    (applied : list value) (aa : arity) (vs : list value)
    (g : arity_component) (rta : arity) (cl0 : value) (c0 : code)
    (ws rest : list value) (aa0 ra1 : arity) :
  pa_ok S (Value_partial_application cl applied aa) ->
  (∀ (id : code_id) (c : code),
     lookup id (static_code S) = Some c -> code_is_tupled c = false) ->
  shape_of_closure_call S cl Indirect_unknown_arity (applied ++ vs)
    (aa ++ [g]) rta
  <> Some (Over_call cl0 c0 ws rest aa0 ra1).
Proof.
  intros Hv Hcodes H.
  apply pa_ok_partial in Hv as [Hb _].
  destruct Hb as (called' & slots' & c' & Hcl' & Hc' & Hlt').
  destruct (shape_of_closure_call_cases _ _ _ _ _ _ _ H)
    as (called & slots & c & vs' & aa' & Hcl & Hc & _ & Hargs & Hcall).
  rewrite Hcl' in Hcl. injection Hcl as <- <-.
  rewrite Hc' in Hc. injection Hc as <-.
  pose proof (Hcodes called' c' Hc') as Htup.
  unfold arguments_for_code in Hargs. rewrite Htup in Hargs.
  injection Hargs as <- <-.
  destruct (shape_of_code_call_cases _ _ _ _ _ _ Hcall)
    as [[_ E] | [(Hlt & _ & _ & _) | (_ & _ & _ & _ & E)]];
    try discriminate E.
  rewrite length_app in Hlt. cbn [length] in Hlt. lia.
Qed.

Lemma closure_of_called (S : static_env) (v : value) (id : code_id)
    (slots : list (value_slot * value)) :
  closure_of S v = Some (id, slots) -> called_closure v = v.
Proof. destruct v; cbn; congruence. Qed.

(* A call of [f] that over-applies nothing, at the shape [ind_targets_f b],
   of a value the code of whose closure called the flow may bring to
   [f]. *)
Lemma ind_call_answered_f_hp (hp0 : heap) (b : bool) (cs : code_shape)
    (kind : call_kind)
    (f : variable) (v : value) (vs : list value) (ra : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets_f CS RCH b kind (Var f) cs -> ra = cs_params_arity cs ->
  pa_ok S v ->
  (∀ (id : code_id) (slots : list (value_slot * value)),
     closure_of S (if b then v else called_closure v) = Some (id, slots) ->
     RCH b f id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros (Hk & (f0 & Hf0 & Hcomp) & _ & Hnu & Hrk) Hra Hv Hflow Hc He Hans
    Hst. revert Hans.
  injection Hf0 as <-.
  destruct b.
  - destruct kind as [id | | ids]; try discriminate Hk.
    assert (Hsc : ∀ S0 : static_env,
              shape_of_call S0 v (Indirect_known_arity ids) vs ra
                (cs_result_arity cs)
              = shape_of_closure_call S0 v (Indirect_known_arity ids) vs ra
                  (cs_result_arity cs))
      by (intros S0; unfold shape_of_call;
          destruct (partial_application_of v) as [[[? ?] ?] | ];
          reflexivity).
    rewrite !Hsc. intros Hans.
    apply (closure_call_answered_r_hp hp0 cs v (Indirect_known_arity ids) vs
             ra);
      try assumption.
    + intros called slots cs' Hclo Hcs'.
      exact (proj1 (Hcomp called cs' (Hflow called slots Hclo) Hcs')).
    + intros cl0 c0 ws rest aa ra1 Hov. exfalso.
      exact (known_arity_no_over S v ids vs ra _ cl0 c0 ws rest aa ra1 Hov).
  - rewrite <- Hra in Hk.
    destruct ra as [ | g [ | g' ra']]; try discriminate Hk.
    pose proof Hst as (_ & _ & Hcode & _).
    assert (Htup : ∀ (id : code_id) (cc : code),
              lookup id (static_code S) = Some cc ->
              code_is_tupled cc = false).
    { intros id cc Hcc.
      destruct (Hcode id cc Hcc) as (cc' & _ & cs' & Hframe & _).
      exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 Hframe)))))). }
    (* The closure [cl] called, whose code the flow brings to [f]. *)
    assert (Hcl : ∀ (cl : value) (kind0 : call_kind) (vs0 : list value)
                    (ra0 : arity),
              (∀ (called : code_id) (slots : list (value_slot * value)),
                 closure_of S cl = Some (called, slots) ->
                 RCH false f called) ->
              (∀ (cl0 : value) (c0 : code) (ws rest : list value)
                 (aa ra1 : arity),
                 shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
                 = Some (Over_call cl0 c0 ws rest aa ra1) ->
                 False) ->
              (∀ p : value,
                 shape_of_closure_call S cl kind0 vs0 ra0 (cs_result_arity cs)
                 = Some (Partial_call p) ->
                 answers (apply_cont_value c [p] S hp0 rd)
                   (apply_cont_value c' [p] S' hp0 rd)) ->
              answers
                (run_call (fun p => apply_cont_value c [p] S hp0 rd)
                   (shape_of_closure_call S cl kind0 vs0 ra0
                      (cs_result_arity cs))
                   (cs_result_arity cs) c e S hp0 rd)
                (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
                   (shape_of_closure_call S' cl kind0 vs0 ra0
                      (cs_result_arity cs))
                   (cs_result_arity cs) c' e' S' hp0 rd)).
    { intros cl kind0 vs0 ra0 Hfl Hov Hans0.
      apply (closure_call_answered_r_hp hp0 cs cl kind0 vs0 ra0);
        try assumption.
      - intros called slots cs' Hclo Hcs'.
        exact (proj1 (Hcomp called cs' (Hfl called slots Hclo) Hcs')).
      - intros cl0 c0 ws rest aa ra1 Hov'. exfalso.
        exact (Hov _ _ _ _ _ _ Hov'). }
    unfold shape_of_call.
    destruct (match kind with Indirect_unknown_arity => true | _ => false end)
      eqn:Hku.
    + destruct kind as [id | | ids]; try discriminate Hku.
      destruct (partial_application_of v) as [[[cl applied] aa] | ] eqn:Hpa.
      * destruct v; try discriminate Hpa. injection Hpa as -> -> ->.
        destruct (kinds_eqb (map kind_of_value vs) (unarize [g]));
          [ | intros _; exact I ].
        intros Hans. apply Hcl; [ | | exact Hans ].
        -- intros called slots Hclo. apply (Hflow called slots).
           exact Hclo.
        -- intros cl0 c0 ws rest aa0 ra1 Hov. exfalso.
           exact (partial_one_no_over S cl applied aa vs g _ cl0 c0 ws rest
                    aa0 ra1 Hv Htup Hov).
      * intros Hans. apply Hcl; [ | | exact Hans ].
        -- intros called slots Hclo. apply (Hflow called slots).
           cbn beta iota. unfold called_closure. rewrite Hpa. exact Hclo.
        -- intros cl0 c0 ws rest aa0 ra1 Hov. exfalso.
           refine (closure_one_no_over S v _ vs g _ cl0 c0 ws rest aa0 ra1 _
                     Hov).
           intros called slots cc Hclo Hcc.
           split; [ exact (Htup called cc Hcc) | ].
           destruct (Hcode called cc Hcc) as (cc' & _ & cs' & Hframe & _).
           destruct Hframe as (Hcs' & _ & _ & Hlen & _).
           pose proof (proj2 (Hcomp called cs'
                                (Hflow called slots
                                   (eq_trans
                                      (f_equal (closure_of S)
                                         (closure_of_called S v called slots
                                            Hclo))
                                      Hclo))
                                Hcs') eq_refl) as Hne.
           intros Hnil. rewrite Hnil in Hlen.
           destruct (cs_params_arity cs'); [ exact (Hne eq_refl) | ].
           discriminate Hlen.
    + assert (Hsc : ∀ S0 : static_env,
                match kind, partial_application_of v with
                | Indirect_unknown_arity, Some (closure, applied, applied_arity)
                  =>
                  match [g] with
                  | [] => None
                  | _ :: _ =>
                    if kinds_eqb (map kind_of_value vs) (unarize [g])
                    then
                      shape_of_closure_call S0 closure Indirect_unknown_arity
                        (applied ++ vs) (applied_arity ++ [g])
                        (cs_result_arity cs)
                    else None
                  end
                | _, _ =>
                  shape_of_closure_call S0 v kind vs [g] (cs_result_arity cs)
                end
                = shape_of_closure_call S0 v kind vs [g] (cs_result_arity cs))
        by (intros S0; destruct kind; try discriminate Hku; reflexivity).
      rewrite !Hsc. intros Hans.
      apply Hcl; [ | | exact Hans ].
      * intros called slots Hclo. apply (Hflow called slots).
        cbn beta iota. rewrite (closure_of_called S v called slots Hclo).
        exact Hclo.
      * intros cl0 c0 ws rest aa0 ra1 Hov. exfalso.
        refine (closure_one_no_over S v _ vs g _ cl0 c0 ws rest aa0 ra1 _
                  Hov).
        intros called slots cc Hclo Hcc.
        split; [ exact (Htup called cc Hcc) | ].
        destruct (Hcode called cc Hcc) as (cc' & _ & cs' & Hframe & _).
        destruct Hframe as (Hcs' & _ & _ & Hlen & _).
        assert (Hfc : closure_of S (called_closure v) = Some (called, slots))
          by (rewrite (closure_of_called S v called slots Hclo); exact Hclo).
        pose proof (proj2 (Hcomp called cs' (Hflow called slots Hfc) Hcs')
                      eq_refl) as Hne.
        intros Hnil. rewrite Hnil in Hlen.
        destruct (cs_params_arity cs'); [ exact (Hne eq_refl) | ].
        discriminate Hlen.
Qed.

Lemma ind_call_answered_f (b : bool) (cs : code_shape) (kind : call_kind)
    (f : variable) (v : value) (vs : list value) (ra : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  ind_targets_f CS RCH b kind (Var f) cs -> ra = cs_params_arity cs ->
  pa_ok S v ->
  (∀ (id : code_id) (slots : list (value_slot * value)),
     closure_of S (if b then v else called_closure v) = Some (id, slots) ->
     RCH b f id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_f_hp empty_heap b cs kind f v vs ra c c' e e' S S'
           rd).
Qed.

(* A call at the shape [ind_targets_o], which over-applies only code of
   [OV]. *)
Lemma ind_call_answered_o_hp (hp0 : heap) (cs : code_shape)
    (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_o CS OV cs ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity)
     (id : code_id) (slots : list (value_slot * value)),
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     closure_of S cl0 = Some (id, slots) -> OV id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hind Hov Hc He Hans Hst. revert Hov Hans.
  destruct (shape_of_call_cases S S' v kind vs ra (cs_result_arity cs))
    as [Hn | (cl & kind0 & vs0 & ra0 & H1 & H2)];
    [ rewrite Hn; intros _ _; exact I | ].
  rewrite H1, H2. intros Hov Hans.
  pose proof Hind as ((Hcomp & _ & Hnu & Hrk) & Hpl).
  apply (closure_call_answered_r_hp hp0 cs cl kind0 vs0 ra0); try assumption.
  - intros called slots cs' _ Hcs'. exact (Hcomp called cs' Hcs').
  - intros cl0 c0 ws rest aa ra1 Hsh.
    split; [ exact (ind_targets_o_r cs Hind) | ].
    intros called slots cs' Hclo Hcs'.
    apply (Hpl called cs' Hcs').
    apply (Hov cl0 c0 ws rest aa ra1 called slots Hsh).
    rewrite (over_call_closure _ _ _ _ _ _ _ _ _ _ _ _ Hsh). exact Hclo.
Qed.

Lemma ind_call_answered_o (cs : code_shape) (kind : call_kind) (v : value)
    (vs : list value) (ra : arity) (c c' e e' : cont_value)
    (S S' : static_env) (rd : read_record) :
  ind_targets_o CS OV cs ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity)
     (id : code_id) (slots : list (value_slot * value)),
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     closure_of S cl0 = Some (id, slots) -> OV id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_o_hp empty_heap cs kind v vs ra c c' e e' S S' rd).
Qed.

(* What a call is, as the call of the closure that it calls. *)
Lemma shape_of_call_called (S S' : static_env) (v : value)
    (kind : call_kind) (vs : list value) (ra rta : arity) :
  shape_of_call S v kind vs ra rta = None
  ∨ ∃ (kind0 : call_kind) (vs0 : list value) (ra0 : arity),
      shape_of_call S v kind vs ra rta
      = shape_of_closure_call S (called_closure v) kind0 vs0 ra0 rta
      ∧ shape_of_call S' v kind vs ra rta
        = shape_of_closure_call S' (called_closure v) kind0 vs0 ra0 rta.
Proof.
  unfold called_closure.
  destruct (partial_application_of v) as [[[cl applied] aa] | ] eqn:Hpa.
  - destruct v; try discriminate Hpa. injection Hpa as -> -> ->.
    unfold shape_of_call. cbn [partial_application_of].
    destruct kind as [id | | ids]; [ left; reflexivity | | left; reflexivity ].
    destruct ra as [ | a ra]; [ left; reflexivity | ].
    destruct (kinds_eqb _ _); [ | left; reflexivity ].
    right. eexists _, _, _. split; reflexivity.
  - right. exists kind, vs, ra.
    unfold shape_of_call. rewrite Hpa. destruct kind; split; reflexivity.
Qed.

(* A call made at a shape that the code [P] fits, the closure that it
   calls being of code of [P]: it over-applies only code of [OV], and what
   is left of the over-application is made at [ind_targets_r]. *)
Lemma ind_call_answered_c_hp (hp0 : heap) (P : code_id -> Prop)
    (cs : code_shape)
    (kind : call_kind) (v : value) (vs : list value) (ra : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ (id : code_id) (cs' : code_shape),
     P id -> CS id = Some cs' ->
     ind_compat_w cs' cs
     ∧ (OV id -> cs_result_arity cs' = [Singleton Value] ->
        cs_results cs' = [Psh_plain])) ->
  no_unboxed (cs_results cs) ->
  cs_result_kinds cs = unarize (cs_result_arity cs) ->
  ind_targets_r CS OV REM cs ->
  (∀ (id : code_id) (slots : list (value_slot * value)),
     closure_of S (called_closure v) = Some (id, slots) -> P id) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity)
     (id : code_id) (slots : list (value_slot * value)),
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     closure_of S cl0 = Some (id, slots) -> OV id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S hp0 rd)
       (apply_cont_value c' [p] S' hp0 rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' hp0 rd).
Proof.
  intros Hcomp Hnu Hrk Hindr Hcl Hov Hc He Hans Hst. revert Hov Hans.
  destruct (shape_of_call_called S S' v kind vs ra (cs_result_arity cs))
    as [Hn | (kind0 & vs0 & ra0 & H1 & H2)];
    [ rewrite Hn; intros _ _; exact I | ].
  rewrite H1, H2. intros Hov Hans.
  apply (closure_call_answered_r_hp hp0 cs (called_closure v) kind0 vs0 ra0);
    try assumption.
  - intros called slots cs' Hclo Hcs'.
    exact (proj1 (Hcomp called cs' (Hcl called slots Hclo) Hcs')).
  - intros cl0 c0 ws rest aa ra1 Hsh.
    split; [ exact Hindr | ].
    intros called slots cs' Hclo Hcs'.
    apply (proj2 (Hcomp called cs' (Hcl called slots Hclo) Hcs')).
    apply (Hov cl0 c0 ws rest aa ra1 called slots Hsh).
    rewrite (over_call_closure _ _ _ _ _ _ _ _ _ _ _ _ Hsh). exact Hclo.
Qed.

Lemma ind_call_answered_c (P : code_id -> Prop) (cs : code_shape)
    (kind : call_kind) (v : value) (vs : list value) (ra : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ (id : code_id) (cs' : code_shape),
     P id -> CS id = Some cs' ->
     ind_compat_w cs' cs
     ∧ (OV id -> cs_result_arity cs' = [Singleton Value] ->
        cs_results cs' = [Psh_plain])) ->
  no_unboxed (cs_results cs) ->
  cs_result_kinds cs = unarize (cs_result_arity cs) ->
  ind_targets_r CS OV REM cs ->
  (∀ (id : code_id) (slots : list (value_slot * value)),
     closure_of S (called_closure v) = Some (id, slots) -> P id) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity)
     (id : code_id) (slots : list (value_slot * value)),
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     closure_of S cl0 = Some (id, slots) -> OV id) ->
  cont_rel
    (Kshape (cs_results cs) (cs_result_kinds cs) true)
    c c' ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  (∀ p : value,
     shape_of_call S v kind vs ra (cs_result_arity cs)
     = Some (Partial_call p) ->
     answers (apply_cont_value c [p] S empty_heap rd)
       (apply_cont_value c' [p] S' empty_heap rd)) ->
  statics_rel S S' ->
  answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_call S v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_call S' v kind vs ra (cs_result_arity cs))
       (cs_result_arity cs) c' e' S' empty_heap rd).
Proof.
  exact (ind_call_answered_c_hp empty_heap P cs kind v vs ra c c' e e' S S' rd).
Qed.

(* A call that returns to a continuation that is no way out does not
   end the run. *)
Lemma run_call_no_exit_hp (hp0 : heap) (sh : list pshape)
    (KS : list flambda_kind)
    (shp : option call_shape) (rta : arity) (c c' e : cont_value)
    (S : static_env) (rd : read_record) (k : continuation)
    (ws : list value) (hp : heap) (rd1 : read_record) :
  cont_rel (Kshape sh KS true) c c' ->
  run_call (fun p => apply_cont_value c [p] S hp0 rd) shp rta c e S
    hp0 rd
  <> Exit k ws hp rd1.
Proof.
  intros Hc Hex.
  destruct shp as [[cl cc ws0 aa | cl cc ws0 rest aa ra1 | p] | ];
    cbn [run_call] in Hex; try discriminate Hex.
  - exact (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hex).
  - exact (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hex).
  - pose proof (cont_rel_steps_hp hp0
      _ _ _ Hc eq_refl [p] S rd) as H.
    rewrite Hex in H. exact H.
Qed.

Lemma run_call_no_exit (sh : list pshape) (KS : list flambda_kind)
    (shp : option call_shape) (rta : arity) (c c' e : cont_value)
    (S : static_env) (rd : read_record) (k : continuation)
    (ws : list value) (hp : heap) (rd1 : read_record) :
  cont_rel (Kshape sh KS true) c c' ->
  run_call (fun p => apply_cont_value c [p] S empty_heap rd) shp rta c e S
    empty_heap rd
  <> Exit k ws hp rd1.
Proof.
  exact (run_call_no_exit_hp empty_heap sh KS shp rta c c' e S rd k ws hp rd1).
Qed.


(* A continuation applied to values related at its shapes: an exit is
   one of the other, and a step is answered by one step or more. *)
Lemma cont_answered_hp (hp0 : heap) (ksh : kshape) (c c' : cont_value) :
  cont_rel ksh c c' ->
  ∀ (vs vs' : list value) (S S' : static_env) (rd : read_record),
    vrel (ks_shapes ksh) vs vs' -> statics_rel S S' ->
    cont_over_ok OV S c vs -> cont_rem_ok REM S c vs ->
    match apply_cont_value c vs S hp0 rd with
    | Undefined => True
    | Exit k ws hp rd1 =>
      ∃ rd1' : read_record,
        apply_cont_value c' vs' S' hp0 rd = Exit k ws hp rd1'
    | Step s1 =>
      ∃ (t0 : state) (n : nat) (t1 : state),
        apply_cont_value c' vs' S' hp0 rd = Step t0
        ∧ run n t0 = Step t1 ∧ R s1 t1
    end.
Proof.
  intros Hc. induction Hc as
    [ksh sh0 ps ps' md md' h h' vars vars' K S0 conts conts' rec rec' Hps
       Hfits Hmd Hmd' Hks Hh Hvars Hconts Hrec Hsk' HGK HIE HIR HFV HFVR
    | ksh k Hplain Hhandler
    | sh_r sh_k KS b c wps wmd k wargs wvars wconts Hin IH Hok
    | sh_r sh_k KS b cps cmd cargs cvars cconts wps wmd wargs wvars wconts k
        Hin _ Hok Hgn Hnw
    | o o' sh KS c c' extra extra' Hin IH Hf Hl Hve
    | sh KS b cs rem ra c c' e e' Htr HKS Hc IHc He _ Hind];
    intros vs vs' S S' rd Hv Hst Hov Hrm.
  - destruct (apply_cont_value
                (Closure (Handler (map fst ps) md h) vars conts rec) vs S
                hp0 rd)
      as [s1 | k ws hp rd1 | ] eqn:Ha; [ | | exact I ].
    + rewrite Hks in Hfits.
      destruct (closure_answered_hp hp0 _ sh0 ps ps' md md' h h' vars vars' K S0
                  conts conts' rec rec' vs vs' S S' rd s1 Hps Hfits Hmd Hmd'
                  Hh Hvars Hconts Hrec Hsk' Hv Hst Ha HGK HIE HIR HFV HFVR)
        as (t1 & Ht1 & Hrel).
      exists t1, 0, t1. split; [ exact Ht1 | split; [ reflexivity | ] ].
      left. exact Hrel.
    + exfalso. cbn [apply_cont_value] in Ha.
      destruct (kinds_eqb _ _); [ | discriminate Ha ].
      destruct (values_of_subkinds _ _ _); [ | discriminate Ha ].
      destruct (bind_params _ _ _); discriminate Ha.
  - rewrite (vrel_plain_eq _ _ _ Hv Hplain). cbn [apply_cont_value].
    exists rd. reflexivity.
  - pose proof (cont_rel_steps_hp hp0
      _ _ _ Hin eq_refl vs S rd)
      as Hsteps.
    destruct (apply_cont_value c vs S hp0 rd)
      as [s1 | k0 ws hp rd1 | ] eqn:Ha; [ | contradiction | exact I ].
    cbn [ks_kinds] in Hsteps. cbn [ks_shapes] in Hv.
    destruct (proj2 Hok vs vs' Hv Hsteps) as [Hwk Hbind].
    destruct (Hbind wvars) as (hv & vs'' & Hb & Hargs & Hv'').
    specialize (IH vs vs'' S S' rd Hv'' Hst Hov Hrm). rewrite Ha in IH.
    destruct IH as (t0 & n & t1 & Ht0 & Hn & Hrel).
    eexists _, (Datatypes.S n), t1. split.
    + unfold wrapper_closure. cbn [apply_cont_value].
      rewrite Hwk, (proj1 Hok), Hb.
      reflexivity.
    + split; [ | exact Hrel ].
      rewrite run_succ, step_apply_cont. cbn [ac_args ac_continuation].
      rewrite Hargs. unfold apply_continuation.
      change (rec_closures [] wvars wconts ++ wconts) with wconts.
      rewrite Ht0. exact Hn.
  - unfold wrapper_closure at 1. cbn [apply_cont_value].
    destruct (kinds_eqb (map kind_of_value vs) (hm_params_kinds cmd)) eqn:Hk;
      [ | exact I ].
    destruct (values_of_subkinds _ vs (hm_params_subkinds cmd)) eqn:Hsk;
      [ | exact I ].
    destruct (bind_params cps vs cvars) as [hv | ] eqn:Hb; [ | exact I ].
    cbn [ks_shapes] in Hv.
    destruct (proj2 Hok vs vs' Hv Hk) as [Hwk Hbind].
    destruct (Hbind cvars wvars hv Hb) as (hv' & Hb' & Hargs).
    eexists _, 0, _. split.
    + unfold wrapper_closure. cbn [apply_cont_value].
      rewrite Hwk.
      rewrite (FlambdaSubkindProofs.values_of_subkinds_same_values S' S vs'
                 _ (proj1 Hst)),
        (proj1 Hok S vs vs' Hv Hk Hsk), Hb'.
      reflexivity.
    + split; [ reflexivity | ]. right. right.
      eexists _, _, (Kshape sh_k KS true).
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads ac_continuation ac_args].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ reflexivity | split; [ exact Hin | ] ].
      split; [ exact Hargs | split; [ exact Hst | ] ].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hgn | exact Hnw ].
  - (* The exception, followed by the extra arguments. *)
    rewrite !apply_with_extra_args.
    pose proof
      (cont_rel_steps_hp hp0
          _ _ _ Hin eq_refl (vs ++ extra) S rd)
      as Hsteps.
    destruct (apply_cont_value c (vs ++ extra) S hp0 rd)
      as [s1 | k0 ws hp rd1 | ] eqn:Ha; [ | contradiction | exact I ].
    cbn [ks_kinds] in Hsteps.
    apply (f_equal (@length flambda_kind)) in Hsteps.
    rewrite length_map, length_app in Hsteps. cbn [length] in Hsteps.
    destruct vs as [ | v [ | v0 vs]]; cbn [length] in Hsteps; [ lia | | lia ].
    cbn [ks_shapes] in Hv.
    pose proof (vrel_fits _ _ _ (vrel_one_extra o sh v vs' extra extra' Hv Hve)
                  (o' :: sh) (Forall2_cons _ _ Hf (fits_list_refl sh)))
      as Hv'.
    specialize (IH (v :: extra) (vs' ++ extra') S S' rd Hv' Hst
                  (cont_over_ok_extra OV S c extra [v] Hov)
                  (cont_rem_ok_extra REM S c extra [v] Hrm)).
    cbn [app] in Ha. rewrite Ha in IH. exact IH.
  - (* What is left of an over-application: the call of the one value
       returned, with the arguments left, as an indirect call. *)
    cbn [ks_shapes] in Hv.
    destruct vs as [ | v [ | v0 vs]];
      try (cbn [apply_cont_value]; exact I).
    destruct (shape_of_call S v Indirect_unknown_arity rem ra
                (cs_result_arity cs))
      as [shp | ] eqn:Hsh.
    2: { cbn [apply_cont_value]. rewrite Hsh. cbn [run_call]. exact I. }
    assert (Hvs : vs' = [v]).
    { assert (Hk : map kind_of_value [v] = KS)
        by (cbn [map]; rewrite (shape_of_call_value _ _ _ _ _ _ _ Hsh), HKS;
            reflexivity).
      exact (vrel_plain_eq _ _ _ (Htr [v] vs' Hv Hk)
               (Forall_cons _ eq_refl (Forall_nil _))). }
    subst vs'. cbn [apply_cont_value].
    cbn [cont_over_ok] in Hov. cbn [cont_rem_ok] in Hrm.
    destruct Hrm as [Hrc Hrm].
    pose proof Hind as (Hcomp & _ & Hnu & Hrk).
    apply (ind_call_answered_c_hp hp0 REM cs Indirect_unknown_arity v rem ra c
             c' e e' S S' rd Hcomp Hnu Hrk Hind Hrc);
      [ | exact Hc | exact He | | exact Hst ].
    + intros cl0 c0 ws rest aa ra1 id slots Hsh' Hclo.
      rewrite Hsh' in Hov. exact (Hov id slots Hclo).
    + intros p Hp. rewrite Hp in Hov, Hrm.
      exact (IHc [p] [p] S S' rd (vrel_no_unboxed_refl _ _ Hnu) Hst Hov
               Hrm).
Qed.

Lemma cont_answered (ksh : kshape) (c c' : cont_value) :
  cont_rel ksh c c' ->
  ∀ (vs vs' : list value) (S S' : static_env) (rd : read_record),
    vrel (ks_shapes ksh) vs vs' -> statics_rel S S' ->
    cont_over_ok OV S c vs -> cont_rem_ok REM S c vs ->
    match apply_cont_value c vs S empty_heap rd with
    | Undefined => True
    | Exit k ws hp rd1 =>
      ∃ rd1' : read_record,
        apply_cont_value c' vs' S' empty_heap rd = Exit k ws hp rd1'
    | Step s1 =>
      ∃ (t0 : state) (n : nat) (t1 : state),
        apply_cont_value c' vs' S' empty_heap rd = Step t0
        ∧ run n t0 = Step t1 ∧ R s1 t1
    end.
Proof.
  exact (cont_answered_hp empty_heap ksh c c').
Qed.

(* What a call of the first run comes to, answered by the second: it
   does not end the run, and a step is answered by steps to a related
   state. *)
Definition call_answers (r r' : step_result) : Prop :=
  match r with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ (t0 : state) (n : nat) (t1 : state),
      r' = Step t0 ∧ run n t0 = Step t1 ∧ R s1 t1
  end.

Lemma answers_call (r r' : step_result) :
  answers r r' -> (∀ k ws hp rd1, r <> Exit k ws hp rd1) ->
  call_answers r r'.
Proof.
  destruct r as [s1 | k ws hp rd1 | ]; intros H Hne;
    [ exact H | exact (Hne _ _ _ _ eq_refl) | exact I ].
Qed.

(* The flow of the first run at a call: the code of a closure that the
   callee [f] holds is in [RCH true f], and that of the closure that a call
   of what [f] holds calls in [RCH false f]. *)
Definition flow_ok (s : state) : Prop :=
  ∀ (ap : apply_expr) (f : variable) (v : value) (id : code_id)
    (slots : list (value_slot * value)),
    state_expr s = Apply ap -> ap_callee ap = Var f ->
    lookup f (state_vars s) = Some v ->
    (closure_of (state_statics s) v = Some (id, slots) -> RCH true f id)
    ∧ (closure_of (state_statics s) (called_closure v) = Some (id, slots) ->
       RCH false f id).

(* A call related is answered by the call of related code: of the code
   it is known to call, or of the code of the closure called. *)
Lemma call_answered (s t : state) :
  related_call s t -> pa_inv s -> flow_ok s ->
  step_over_ok OV s -> step_rem_ok REM s ->
  call_answers (step s) (step t).
Proof.
  intros Hrc Hinv Hflow Hover Hrem.
  destruct s as [p vars conts S hp0 rd], t as [q vars' conts' S' hp' rd'].
  destruct Hrc as (ap & ap' & cs & Hp & Hq & Hcall & Hvars & Hret & Hexn & Hst
                   & Hhp & Hrd).
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst p q hp' rd'.
  unfold step_over_ok in Hover.
  cbn [state_expr state_vars state_conts state_statics] in Hover.
  unfold step_rem_ok in Hrem.
  cbn [state_expr state_vars state_conts state_statics] in Hrem.
  destruct Hcall as (Htarget & Hcallee & Hcplain & Hargs & Hnd & Haa & Hra
                     & Hlen & Hkinds & Hexn_eq).
  rewrite !step_apply.
  rewrite Hcallee, <- (plain_simple2_eval M dead vars vars' _ Hvars Hcplain).
  destruct (eval_simple vars (ap_callee ap)) as [callee | ] eqn:Hcv;
    [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs;
    [ | exact I ].
  destruct (args_vrel M dead _ _ _ Hargs vars vars' vs Hvars Hvs)
    as (vs' & Hvs' & Hv).
  rewrite Hvs'.
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ] eqn:Hex;
    [ | exact I ].
  destruct (Hexn extra eq_refl) as (extra' & Hex' & Hexc).
  rewrite Hex'.
  (* A call of code that never returns is of the code it is known to
     call, whose frames need not be related. *)
  assert (Htarget' :
    (∃ id : code_id,
       ap_call_kind ap = Direct id ∧ ap_call_kind ap' = Direct id
       ∧ CS id = Some cs
       ∧ (NR id = false ->
          cont_rel
            (Kshape (cs_results cs) (cs_result_kinds cs) true)
            (resolve (ap_continuation ap) conts)
            (resolve (ap_continuation ap') conts')))
    ∨ (ap_call_kind ap' = ap_call_kind ap
       ∧ (ind_targets_k CS (ap_call_kind ap) cs ∨ ind_targets_1 CS cs
          ∨ (∃ b : bool,
               ind_targets_f CS RCH b (ap_call_kind ap) (ap_callee ap) cs)
          ∨ ind_targets_o CS OV cs
          ∨ ind_targets_fo CS RCH OV REM (ap_callee ap) cs)
       ∧ ap_args_arity ap = cs_params_arity cs
       ∧ ap_return_arity ap = cs_result_arity cs
       ∧ cont_rel
           (Kshape (cs_results cs) (cs_result_kinds cs) true)
           (resolve (ap_continuation ap) conts)
           (resolve (ap_continuation ap') conts'))).
  { destruct Hret as [Hret | (id & Hk & Hcs & Hnr)].
    - destruct Htarget as [(id & Hkind & Hkind' & Hcs)
                          | (Hkind & Hind & Haa0 & Hra0)];
        [ left; exists id; refine (conj Hkind (conj Hkind' (conj Hcs _)));
          intros _; exact Hret
        | right; exact (conj Hkind (conj Hind (conj Haa0 (conj Hra0 Hret))))
        ].
    - left. exists id. split; [ exact Hk | ].
      split; [ | split; [ exact Hcs | intros Hf; rewrite Hnr in Hf;
                                       discriminate Hf ] ].
      destruct Htarget as [(id0 & Hk0 & Hk0' & _) | (Hk0 & _)];
        [ rewrite Hk in Hk0; injection Hk0 as <-; exact Hk0'
        | rewrite Hk0; exact Hk ]. }
  clear Htarget Hret.
  destruct Htarget' as [(id & Hkind & Hkind' & Hcs & Hret)
                       | (Hkind & Hind & Haa0 & Hra0 & Hret)].
  2: {
    (* A call whose code is not known. *)
    assert (Hpl : Forall (fun o => o = Psh_plain) (cs_params cs)
                  ∧ no_unboxed (cs_results cs))
      by (destruct Hind
            as [Hind | [(_ & Hind & _) | [(bb & _ & _ & Hpl0 & Hnu0 & _)
                                         | [(Hindo & _)
                                           | (_ & Hpl0 & Hnu0 & _)]]]];
          [ exact (conj (proj1 (proj2 (ind_targets_k_w _ _ Hind)))
                     (proj1 (proj2 (proj2 (ind_targets_k_w _ _ Hind)))))
          | exact (conj (proj1 (proj2 Hind)) (proj1 (proj2 (proj2 Hind))))
          | exact (conj Hpl0 Hnu0)
          | exact (conj (proj1 (proj2 Hindo)) (proj1 (proj2 (proj2 Hindo))))
          | exact (conj Hpl0 Hnu0) ]).
    destruct Hpl as [Hpl Hnu].
    assert (Hvv : vs' = vs) by exact (vrel_plain_eq _ _ _ Hv Hpl).
    subst vs'.
    rewrite Hkind, Haa, Hra, <- Haa0, Hra0.
    unfold call_function.
    (* What the first run over-applies, and where it returns what it
       partially applies. *)
    pose proof (Hover callee vs eq_refl eq_refl) as Hso.
    rewrite Hra0 in Hso.
    pose proof (Hrem callee vs eq_refl eq_refl) as Hsr.
    rewrite Hra0 in Hsr.
    assert (Hans :
      ∀ p : value,
        shape_of_call S callee (ap_call_kind ap) vs (ap_args_arity ap)
          (cs_result_arity cs)
        = Some (Partial_call p) ->
        answers
          (apply_cont_value (resolve (ap_continuation ap) conts) [p] S
             hp0 rd)
          (apply_cont_value (resolve (ap_continuation ap') conts') [p] S'
             hp0 rd)).
    { intros p Hp. rewrite Hp in Hso, Hsr.
      exact (cont_answered_hp hp0 _ _ _ Hret [p] [p] S S' rd
               (vrel_no_unboxed_refl _ _ Hnu) Hst Hso Hsr). }
    assert (Hov :
      ∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity)
        (id : code_id) (slots : list (value_slot * value)),
        shape_of_call S callee (ap_call_kind ap) vs (ap_args_arity ap)
          (cs_result_arity cs)
        = Some (Over_call cl0 c0 ws rest aa ra1) ->
        closure_of S cl0 = Some (id, slots) -> OV id).
    { intros cl0 c0 ws rest aa ra1 id slots Hsh Hclo. rewrite Hsh in Hso.
      exact (Hso id slots Hclo). }
    destruct Hind as [Hind | [Hind1 | [Hindf | [Hindo | Hindfo]]]].
    5: {
      pose proof Hindfo as ((f & Hcal & Hcomp) & _ & Hnu0 & Hrk0).
      pose proof Hcv as Hcv'. rewrite Hcal in Hcv'.
      exact (answers_call _ _
               (ind_call_answered_c_hp hp0
                  (fun id => RCH false f id ∨ REM id) cs
                  (ap_call_kind ap) callee vs (ap_args_arity ap) _ _ _ _ S S'
                  rd Hcomp Hnu0 Hrk0 (ind_targets_fo_r _ cs Hindfo)
                  (fun id slots Hclo =>
                     or_introl
                       (proj2 (Hflow ap f callee id slots eq_refl Hcal Hcv')
                          Hclo))
                  Hov Hret Hexc Hans Hst)
               (fun k ws hp1 rd1 =>
                  run_call_no_exit_hp hp0 _ _ _ _ _ _ _ _ _ k ws hp1 rd1
                    Hret)). }
    4: {
      exact (answers_call _ _
               (ind_call_answered_o_hp hp0 cs (ap_call_kind ap) callee vs
                  (ap_args_arity ap) _ _ _ _ S S' rd Hindo Hov Hret Hexc Hans
                  Hst)
               (fun k ws hp1 rd1 =>
                  run_call_no_exit_hp hp0 _ _ _ _ _ _ _ _ _ k ws hp1 rd1
                    Hret)). }
    3: {
      destruct Hindf as (bf & Hindf).
      pose proof (pa_inv_eval_simple _ _ _ Hinv Hcv) as Hpav.
      pose proof Hindf as (_ & (f & Hcal & _) & _).
      rewrite Hcal in Hindf, Hcv.
      exact (answers_call _ _
               (ind_call_answered_f_hp hp0 bf cs (ap_call_kind ap) f callee vs
                  (ap_args_arity ap) _ _ _ _ S S' rd Hindf Haa0 Hpav
                  (fun id slots Hclo =>
                     match bf as b0
                       return closure_of S (if b0 then callee
                                            else called_closure callee)
                              = Some (id, slots) -> RCH b0 f id
                     with
                     | true => fun H =>
                       proj1 (Hflow ap f callee id slots eq_refl Hcal Hcv) H
                     | false => fun H =>
                       proj2 (Hflow ap f callee id slots eq_refl Hcal Hcv) H
                     end Hclo)
                  Hret Hexc Hans Hst)
               (fun k ws hp1 rd1 =>
                  run_call_no_exit_hp hp0 _ _ _ _ _ _ _ _ _ k ws hp1 rd1
                    Hret)). }
    2: {
      exact (answers_call _ _
               (ind_call_answered_1_hp hp0 cs (ap_call_kind ap) callee vs
                  (ap_args_arity ap) _ _ _ _ S S' rd Hind1 Haa0
                  (pa_inv_eval_simple _ _ _ Hinv Hcv) Hret Hexc Hans Hst)
               (fun k ws hp1 rd1 =>
                  run_call_no_exit_hp hp0 _ _ _ _ _ _ _ _ _ k ws hp1 rd1
                    Hret)). }
    exact (answers_call _ _
             (ind_call_answered_k_hp hp0 cs (ap_call_kind ap) callee vs
                (ap_args_arity ap) _ _ _ _ S S' rd Hind Hret Hexc Hans Hst)
             (fun k ws hp1 rd1 =>
                run_call_no_exit_hp hp0 _ _ _ _ _ _ _ _ _ k ws hp1 rd1 Hret)). }
  unfold call_function, run_call, shape_of_call.
  rewrite Hkind, Hkind'. cbn beta iota.
  unfold shape_of_closure_call.
  destruct Hst as (Hval & Hkeys & Hcode & Hsok).
  rewrite (closure_of_values S S' callee Hval).
  destruct (closure_of S callee) as [[called slots] | ];
    [ | exact I ].
  destruct (Pos.eqb called id) eqn:Hid; [ | exact I ].
  apply Pos.eqb_eq in Hid. subst called.
  destruct (lookup id (static_code S)) as [c | ] eqn:Hc;
    [ | exact I ].
  destruct (Hcode id c Hc) as (c' & Hc' & cs' & Hframe & Hbody).
  rewrite Hc'.
  destruct Hframe as (Hcs' & Hpa & Hra' & Hlenc & _ & Htup & Htup' & Hmc & Hmcf
                      & Hmcv & Hret_eq & Hexn_eq' & Hbs & Hsk' & sh & pk & pk'
                      & Hpk & Hpk' & Hps & Hfits).
  rewrite Hcs in Hcs'. injection Hcs' as <-.
  unfold arguments_for_code. rewrite Htup, Htup'. cbn beta iota.
  unfold shape_of_code_call.
  rewrite Hlenc, Hlen, Nat.eqb_refl, Haa, Hpa, Nat.eqb_refl.
  cbn beta iota. unfold call_code.
  destruct (binds_statics (code_body c)) eqn:Hbc; [ exact I | ].
  rewrite (impl_false _ _ Hbs eq_refl).
  destruct (kinds_eqb (map kind_of_value vs) (unarize (ap_args_arity ap))
            && kinds_per_parameter_eqb
                 (unarize_per_parameter (ap_args_arity ap))
                 (unarize_per_parameter (code_params_arity c))
            && arity_eqb (ap_return_arity ap) (code_result_arity c)) eqn:Htest;
    [ | exact I ].
  apply andb_true_iff in Htest as [Htest _].
  apply andb_true_iff in Htest as [Htk _].
  apply kinds_eqb_eq in Htk.
  assert (Htest' :
    kinds_eqb (map kind_of_value vs') (unarize (cs_params_arity cs))
    && kinds_per_parameter_eqb
         (unarize_per_parameter (cs_params_arity cs))
         (unarize_per_parameter (code_params_arity c'))
    && arity_eqb (ap_return_arity ap') (code_result_arity c') = true).
  { rewrite Hpa, Hra, Hra',
      (vrel_shape_kinds _ _ _ Hv Hnd), Htk, <- Hkinds, kinds_eqb_refl,
      arity_eqb_refl.
    rewrite (proj2 (kinds_per_parameter_eqb_eq _ _) eq_refl). reflexivity. }
  rewrite Htest'. cbn [negb].
  destruct (values_of_subkinds S vs (code_params_subkinds c)) eqn:Hsk;
    cbn [negb]; [ | exact I ].
  rewrite (sks_follow2_statics _ _ _ S S' vs vs' Hsk' Hval Hv Hsk).
  cbn [negb].
  rewrite Hpk, Hmc.
  destruct (bind_params (map fst pk) vs [(code_my_closure c, callee)])
    as [hv | ] eqn:Hb; [ | exact I ].
  assert (Henv0 : env_rel2 M dead [(code_my_closure c, callee)]
                    [(code_my_closure c, callee)])
    by exact (env_rel2_bind_same M dead [] [] _ callee (env_rel2_empty M dead)
                Hmcf Hmcv).
  destruct (bind_vrel M M_distinct dead _ _ _ (vrel_fits _ _ _ Hv _ Hfits)
              pk pk' _ _ hv Hps Henv0 Hb)
    as (hv' & Hb' & Hrel).
  rewrite Hpk', Hb'.
  eexists _, 0, _. split; [ reflexivity | split; [ reflexivity | ] ].
  left. exists (code_K_of NR id c cs).
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads].
  split; [ exact Hbody | ].
  split; [ exact Hrel | ].
  split;
    [ | split; [ exact (conj Hval (conj Hkeys (conj Hcode Hsok))) | ] ].
  2: { destruct (Hsok id c Hc) as [Hok HIE].
       split; [ reflexivity | split; [ reflexivity | ] ].
       split; [ exact (GK_code id c cs Hok Hcs) | ].
       split; [ exact HIE | exact (FV_code id c cs Hok) ]. }
  rewrite Hret_eq, Hexn_eq'. unfold code_K_of, code_K_never, code_K.
  destruct (NR id); [ apply conts_rel_never
                    | apply conts_rel_cons; [ exact (Hret eq_refl) | ] ];
    (constructor; [ exact Hexc | constructor ]).
Qed.

(* A call answered is a step answered. *)
Lemma call_answers_answered (s t : state) :
  call_answers (step s) (step t) -> answered R eq measure s t.
Proof.
  unfold answered, call_answers.
  destruct (step s) as [s1 | k ws hp rd1 | ];
    [ | intros [] | intros _; exact I ].
  intros (t0 & n & t1 & Ht0 & Hn & Hrel).
  destruct n as [ | n].
  - cbn [run] in Hn. injection Hn as <-.
    right. left. exists t0. split; [ exact Ht0 | exact Hrel ].
  - right. right. right. exists t1, n. split; [ | exact Hrel ].
    rewrite run_succ, Ht0. exact Hn.
Qed.



(* The exception continuations of related calls, with their extra
   arguments, are related at the shape of the exceptions of the code. *)
Lemma exn_rel (K : finite_map kshape) (conts conts' : cont_env)
    (vars vars' : env) (o : pshape) (ap ap' : apply_expr) :
  conts_rel
      K conts conts' -> env_rel2 M dead vars vars' ->
  exn_call_rel M dead K o ap ap' ->
  ∀ extra : list value,
    eval_simples vars (exn_extra_simples ap) = Some extra ->
    ∃ extra' : list value,
      eval_simples vars' (exn_extra_simples ap') = Some extra'
      ∧ cont_rel (Kshape [o] [Value] false)
          (with_extra_args (resolve (ap_exn_continuation ap) conts) extra)
          (with_extra_args (resolve (ap_exn_continuation ap) conts')
             extra').
Proof.
  intros Hconts Hvars He extra Hextra.
  destruct He as [(Hx & Hx' & He) | (o_k & sh & KS & Hl & Hf & Hargs & Hlen)].
  - unfold exn_extra_simples in Hextra |- *. rewrite Hx in Hextra.
    rewrite Hx'. cbn [map eval_simples] in Hextra. injection Hextra as <-.
    exists [].
    split; [ reflexivity | ]. cbn [with_extra_args].
    destruct (resolve_rel2 K conts conts'
                (ap_exn_continuation ap) Hconts)
      as [(Hl & -> & ->) | [(ksh & Hl & Hc) | Hl]].
    + destruct He as [(_ & ->) | (o_k & He & _)];
        [ | rewrite He in Hl; discriminate Hl ].
      apply cont_rel_outer; [ repeat constructor | reflexivity ].
    + destruct He as [(He & _) | (o_k & He & Hf)]; rewrite He in Hl;
        [ discriminate Hl | ].
      injection Hl as <-.
      exact (cont_rel_refit_fits _ [o] _ _ Hc
               (Forall2_cons _ _ Hf (Forall2_nil _))).
    + unfold never_ksh in Hl.
      destruct He as [(He & _) | (o_k & He & _)]; rewrite He in Hl;
        congruence.
  - destruct (args_vrel M dead _ _ _ Hargs vars vars' extra Hvars Hextra)
      as (extra' & Hextra' & Hve).
    exists extra'. split; [ exact Hextra' | ].
    destruct (resolve_rel2 K conts conts'
                (ap_exn_continuation ap) Hconts)
      as [(Hl' & _) | [(ksh & Hl' & Hc) | Hl']]; rewrite Hl in Hl';
      [ discriminate Hl' | | unfold never_ksh in Hl'; congruence ].
    injection Hl' as <-.
    apply (cont_rel_extra o o_k sh KS); try assumption.
    rewrite (eval_simples_len _ _ _ Hextra). unfold exn_extra_simples.
    rewrite length_map. exact Hlen.
Qed.

Lemma find_arm_rel2 (K : finite_map kshape) (i : Z)
    (arms arms' : list (Z * apply_cont)) :
  Forall2
    (fun (arm arm' : Z * apply_cont) =>
       fst arm' = fst arm ∧ ac_rel2 M dead K (snd arm) (snd arm'))
    arms arms' ->
  ∀ ac : apply_cont,
    find_arm i arms = Some ac ->
    ∃ ac' : apply_cont, find_arm i arms' = Some ac' ∧ ac_rel2 M dead K ac ac'.
Proof.
  induction 1 as [ | [d ac0] [d' ac0'] arms arms' [Hd Hac] _ IH];
    intros ac Hfind; [ discriminate Hfind | ].
  simpl in Hd, Hac, Hfind |- *. subst d'. destruct (Z.eqb i d).
  - injection Hfind as <-. exists ac0'. split; [ reflexivity | exact Hac ].
  - exact (IH ac Hfind).
Qed.

(* The [Let]s of the variables of the fields of an unboxed variable run,
   and bind them as the relation asks. *)
Lemma lets_case2 (vars vars' : env) (x : variable) (fields : unboxed_fields)
    (w : value) (l : list (variable * flambda_kind * simple)) (body : expr)
    (conts : cont_env) (statics : static_env) (hp : heap) (rcd : read_record) :
  env_rel2 M dead vars vars' -> fields_of M x = Some fields ->
  map lets_variable l = leaf_variables fields ->
  (∀ (v : variable) (kind : flambda_kind) (s : simple) (v' : variable),
     (v, kind, s) ∈ l -> v' ∈ leaf_variables fields -> s <> Var v') ->
  (∀ (v : variable) (kind : flambda_kind) (s : simple),
     (v, kind, s) ∈ l ->
     ∃ w' : value, eval_simple vars' s = Some w' ∧ kind_of_value w' = kind) ->
  (∀ (p : list field) (v : variable) (k : flambda_kind),
     upath Value (Unboxed fields) p v k ->
     ∃ (s : simple) (w' : value),
       (v, k, s) ∈ l ∧ eval_simple vars' s = Some w'
       ∧ path_value p w = Some w') ->
  ∃ vars1 : env,
    run (length l) (State (lets l body) vars' conts statics hp rcd)
    = Step (State body vars1 conts statics hp rcd)
    ∧ env_rel2 M dead ((x, w) :: vars) vars1.
Proof.
  intros Hvars Hx Hvl Hread Heval Hpaths.
  destruct (lets_run l body vars' conts statics hp rcd)
    as (vars1 & Hrun & Hother & Hbound).
  - rewrite Hvl. exact (leaves_nodup M M_distinct x fields Hx).
  - intros v kind s v' Hin Hv'. rewrite Hvl in Hv'.
    exact (Hread v kind s v' Hin Hv').
  - exact Heval.
  - exists vars1. split; [ exact Hrun | ].
    apply (env_rel2_bind_fields M M_distinct dead vars vars' vars1 x fields w
             Hvars Hx).
    + intros z Hz. apply Hother. rewrite Hvl. exact Hz.
    + intros p v k Hp. destruct (Hpaths p v k Hp) as (s & w' & Hin & Hs & Hpw).
      destruct (Heval v k s Hin) as (w'' & Hs' & Hk).
      rewrite Hs in Hs'. injection Hs' as <-.
      exists w'. split; [ exact Hpw | ].
      split; [ exact (Hbound v k s w' Hin Hs) | exact Hk ].
Qed.

Lemma answer_steps (s1 t t0 t1 : state) (n : nat) :
  step t = Step t0 -> run n t0 = Step t1 -> R s1 t1 ->
  (∃ t' : state, step t = Step t' ∧ R s1 t')
  ∨ (∃ (t' : state) (m : nat), run (S (S m)) t = Step t' ∧ R s1 t').
Proof.
  intros Ht Hn Hrel. destruct n as [ | m].
  - simpl in Hn. injection Hn as <-. left. exists t0. split; assumption.
  - right. exists t1, m. rewrite run_succ, Ht. split; [ exact Hn | exact Hrel ].
Qed.

Lemma pending_answered (s t : state) :
  related_pending0 s t -> step_over_ok OV s ->
  step_rem_ok REM s ->
  answered R eq measure s t.
Proof.
  destruct s as [p vars conts S hp0 rd], t as [q vars' conts' S' hp' rd'].
  intros (ac & ac' & ksh & Hp & Hq & Hk & Hc & Hargs & Hst & Hhp & Hrd)
    Hover Hrem.
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst p q hp' rd'. unfold answered.
  unfold step_over_ok in Hover.
  cbn [state_expr state_vars state_conts state_statics] in Hover.
  unfold step_rem_ok in Hrem.
  cbn [state_expr state_vars state_conts state_statics] in Hrem.
  rewrite step_apply_cont.
  destruct (eval_simples vars (ac_args ac)) as [vs | ] eqn:Hvs; [ | exact I ].
  destruct (Hargs vs eq_refl) as (vs' & Hvs' & Hv).
  unfold apply_continuation.
  pose proof (cont_answered_hp hp0 ksh _ _ Hc vs vs' S S' rd Hv Hst
                (Hover vs eq_refl) (Hrem vs eq_refl))
    as Ha.
  destruct (apply_cont_value (resolve (ac_continuation ac) conts) vs S
              hp0 rd)
    as [s1 | k ws hp1 rd1 | ] eqn:Hs; [ | | exact I ].
  - destruct Ha as (t0 & n & t1 & Ht0 & Hn & Hrel).
    right.
    assert (Ht : step (State (Apply_cont ac') vars' conts' S' hp0 rd)
                 = Step t0).
    { rewrite step_apply_cont, Hvs'. unfold apply_continuation.
      exact Ht0. }
    destruct (answer_steps s1 _ t0 t1 n Ht Hn Hrel) as [H | H];
      [ left; exact H | right; right; exact H ].
  - destruct Ha as (rd1' & Ha). exists ws, rd1'. split; [ | reflexivity ].
    rewrite step_apply_cont, Hvs'. unfold apply_continuation.
    exact Ha.
Qed.

(* [call_code_same] for code of [NR], whose body is related with its return
   continuation described by [never_ksh]: the frames [r] and [r'] are
   any. *)
Lemma call_code_never_hp (hp0 : heap) (id : code_id) (c c' : code)
    (cs' : code_shape) (cl : value) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  code_frame M dead CS id c c' cs' ->
  uc M dead CS NR RCH OV REM
      (code_K_of NR id c cs') (code_body c) (code_body c') ->
  NR id = true ->
  cs_keeps cs' = true -> Forall (fun o => o = Psh_plain) (cs_params cs') ->
  cont_rel (Kshape [cs_exn cs'] [Value] false) x x' ->
  statics_rel S S' ->
  call_code cl c vs ra rta r x S hp0 rd = Step s1 ->
  lookup id (static_code S) = Some c ->
  ∃ t1 : state,
    call_code cl c' vs ra rta r' x' S' hp0 rd = Step t1
    ∧ related_main s1 t1.
Proof.
  intros Hframe Hbody Hnr Hkeeps Hppl Hx Hst Hcall Hlc.
  destruct (proj2 (proj2 (proj2 Hst)) id c Hlc) as [Hok HIE].
  destruct Hframe as (Hcs' & Hpa & Hra' & Hlenc & Hkeepa & Htup & Htup' & Hmc
                      & Hmcf & Hmcv & Hret_eq & Hexn_eq' & Hbs & Hsk' & sh & pk
                      & pk' & Hpk & Hpk' & Hps & Hfits).
  destruct (Hkeepa Hkeeps) as [Hpa1 Hra1].
  unfold call_code in Hcall |- *.
  destruct (binds_statics (code_body c)) eqn:Hbc; [ discriminate Hcall | ].
  rewrite (impl_false _ _ Hbs eq_refl).
  rewrite Hpa, Hra', <- Hpa1, <- Hra1.
  destruct (negb
              (kinds_eqb (map kind_of_value vs) (unarize ra)
               && kinds_per_parameter_eqb (unarize_per_parameter ra)
                    (unarize_per_parameter (code_params_arity c))
               && arity_eqb rta (code_result_arity c)))
    eqn:Htest; [ discriminate Hcall | ].
  destruct (values_of_subkinds S vs (code_params_subkinds c)) eqn:Hsk;
    cbn [negb] in Hcall; [ | discriminate Hcall ].
  rewrite (sks_follow2_statics _ _ _ S S' vs vs Hsk' (proj1 Hst)
             (vrel_plain_refl _ vs Hppl) Hsk).
  cbn [negb].
  rewrite Hpk in Hcall. rewrite Hpk', Hmc.
  destruct (bind_params (map fst pk) vs [(code_my_closure c, cl)])
    as [hv | ] eqn:Hb; [ | discriminate Hcall ].
  injection Hcall as <-.
  assert (Henv0 : env_rel2 M dead [(code_my_closure c, cl)]
                    [(code_my_closure c, cl)])
    by exact (env_rel2_bind_same M dead [] [] _ cl (env_rel2_empty M dead)
                Hmcf Hmcv).
  destruct (bind_vrel M M_distinct dead _ _ _
              (vrel_fits _ _ _ (vrel_plain_refl _ vs Hppl) _ Hfits)
              pk pk' _ _ hv Hps Henv0 Hb)
    as (hv' & Hb' & Hrel).
  rewrite Hb'. eexists. split; [ reflexivity | ].
  exists (code_K_of NR id c cs').
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads].
  split; [ exact Hbody | ].
  split; [ exact Hrel | ].
  split; [ | split; [ exact Hst | ] ].
  2: { split; [ reflexivity | split; [ reflexivity | ] ].
       split; [ exact (GK_code id c cs' Hok Hcs') | ].
       split; [ exact HIE | exact (FV_code id c cs' Hok) ]. }
  rewrite Hret_eq, Hexn_eq'. unfold code_K_of, code_K_never. rewrite Hnr.
  apply conts_rel_never. constructor; [ exact Hx | constructor ].
Qed.

Lemma call_code_never (id : code_id) (c c' : code) (cs' : code_shape)
    (cl : value) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rd : read_record)
    (s1 : state) :
  code_frame M dead CS id c c' cs' ->
  uc M dead CS NR RCH OV REM
      (code_K_of NR id c cs') (code_body c) (code_body c') ->
  NR id = true ->
  cs_keeps cs' = true -> Forall (fun o => o = Psh_plain) (cs_params cs') ->
  cont_rel (Kshape [cs_exn cs'] [Value] false) x x' ->
  statics_rel S S' ->
  call_code cl c vs ra rta r x S empty_heap rd = Step s1 ->
  lookup id (static_code S) = Some c ->
  ∃ t1 : state,
    call_code cl c' vs ra rta r' x' S' empty_heap rd = Step t1
    ∧ related_main s1 t1.
Proof.
  exact (call_code_never_hp empty_heap id c c' cs' cl vs ra rta r r' x x' S
           S' rd s1).
Qed.

(* A partial application is made only with fewer groups of arguments than
   the code has parameters. *)
Lemma shape_partial_fewer (cl : value) (c : code) (vs : list value)
    (ra rta : arity) (p : value) :
  shape_of_code_call cl c vs ra rta = Some (Partial_call p) ->
  length ra < length (code_params_arity c).
Proof.
  unfold shape_of_code_call. cbv zeta.
  destruct (Nat.eqb (length ra) (length (code_params_arity c))) eqn:Heq;
    [ intros H; discriminate H | ].
  destruct (negb _); [ intros H; discriminate H | ].
  destruct (Nat.ltb (length (code_params_arity c)) (length ra)) eqn:Hlt;
    [ intros H; discriminate H | ].
  intros _. apply Nat.eqb_neq in Heq. apply Nat.ltb_ge in Hlt. lia.
Qed.

(* A call of the closure [cl] whose code is of [NR] and is entered by a full
   call or an over-application, never by a partial application: the body
   is entered in related states, whatever the frames [c] and [c']. *)
Lemma never_closure_answered_hp (hp0 : heap) (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 rta : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ id : code_id, kind0 <> Direct id) ->
  (∀ (called : code_id) (slots : list (value_slot * value))
     (cs' : code_shape),
     closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
     NR called = true ∧ cs_keeps cs' = true
     ∧ Forall (fun o => o = Psh_plain) (cs_params cs')
     ∧ fits (cs_exn cs') (cs_exn cs)
     ∧ (known_arity_kind kind0 = false ->
        length (cs_params_arity cs') <= length ra0)) ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  statics_rel S S' ->
  call_answers
    (run_call (fun p => apply_cont_value c [p] S hp0 rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 rta) rta c e S hp0 rd)
    (run_call (fun p => apply_cont_value c' [p] S' hp0 rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 rta) rta c' e' S'
       hp0 rd).
Proof.
  intros Hnd Hcomp He Hst.
  pose proof Hst as (Hval & Hkeys & Hcode & Hsok).
  unfold shape_of_closure_call. cbv zeta.
  rewrite (closure_of_values S S' cl Hval).
  destruct (closure_of S cl) as [[called slots] | ] eqn:Hclo; [ | exact I ].
  (* The tests of a call of known arity read the same code in both. *)
  assert (Hkf : known_arity_full S' called ra0
                = known_arity_full S called ra0).
  { unfold known_arity_full.
    destruct (lookup called (static_code S)) as [cc | ] eqn:Hcc.
    - destruct (Hcode called cc Hcc) as (cc' & Hcc' & cs' & Hframe & _).
      rewrite Hcc'.
      destruct Hframe as (_ & Hpa' & _ & Hlen & _ & Htup1 & Htup1' & _).
      destruct ra0 as [ | a0 ra0]; [ reflexivity | ]. cbv beta iota.
      rewrite Htup1, Htup1', Hpa', Hlen. reflexivity.
    - rewrite (lookup_none_keys _ _ called Hkeys Hcc). reflexivity. }
  rewrite Hkf.
  destruct (match kind0 with
            | Direct named => Pos.eqb called named
            | Indirect_unknown_arity => true
            | Indirect_known_arity code_ids =>
              code_ids_allow code_ids called
              && known_arity_full S called ra0
            end) eqn:Hexp; [ | exact I ].
  destruct (lookup called (static_code S)) as [cc | ] eqn:Hcc; [ | exact I ].
  destruct (Hcode called cc Hcc) as (cc' & Hcc' & cs' & Hframe & Hbody).
  rewrite Hcc'.
  pose proof Hframe as (Hcs' & Hpa & Hra' & Hlen & Hkeepa & Htup & Htup' & _).
  destruct (Hcomp called slots cs' eq_refl Hcs')
    as (Hnr & Hkeeps & Hppl & Hexf & Hfew).
  destruct (Hkeepa Hkeeps) as [Hpa1 Hra1].
  unfold arguments_for_code. rewrite Htup, Htup'. cbn beta iota.
  rewrite (shape_code_swap cl cc cc' vs0 ra0 rta) by congruence.
  assert (Hx : cont_rel
                 (Kshape [cs_exn cs'] [Value] false) e e')
    by exact (cont_rel_refit_fits _ [cs_exn cs'] e e'
                He (Forall2_cons _ _ Hexf (Forall2_nil _))).
  destruct (shape_of_code_call cl cc vs0 ra0 rta)
    as [[cl0 c0 ws aa | cl0 c0 ws rest aa ra1 | p] | ] eqn:Hshape;
    [ | | | exact I ].
  - (* A full call. *)
    rewrite (shape_full_code _ _ _ _ _ _ _ _ _ Hshape). cbn [run_call].
    destruct (call_code cl0 cc ws aa rta c e S hp0 rd)
      as [s1 | k ws1 hp1 rd1 | ] eqn:Hcall;
      [ | destruct (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hcall)
        | exact I ].
    destruct (call_code_never_hp hp0 called cc cc' cs' cl0 ws aa rta c c' e e'
                S S' rd s1 Hframe Hbody Hnr Hkeeps Hppl Hx Hst Hcall Hcc)
      as (t1 & Ht1 & Hrel).
    exists t1, 0, t1. split; [ exact Ht1 | split; [ reflexivity | ] ].
    left. exact Hrel.
  - (* An over-application: the code entered first is of [NR]. *)
    destruct (shape_over_code _ _ _ _ _ _ _ _ _ _ _ Hshape) as [-> _].
    cbn [run_call]. rewrite Hra', <- Hra1.
    destruct (call_code cl0 cc ws aa (code_result_arity cc)
                (Over_application rest ra1 rta c e) e S hp0 rd)
      as [s1 | k ws1 hp1 rd1 | ] eqn:Hcall;
      [ | destruct (call_code_no_exit _ _ _ _ _ _ _ _ _ _ _ _ _ _ Hcall)
        | exact I ].
    destruct (call_code_never_hp hp0 called cc cc' cs' cl0 ws aa
                (code_result_arity cc) (Over_application rest ra1 rta c e)
                (Over_application rest ra1 rta c' e') e e' S S' rd s1 Hframe
                Hbody Hnr Hkeeps Hppl Hx Hst Hcall Hcc)
      as (t1 & Ht1 & Hrel).
    exists t1, 0, t1. split; [ exact Ht1 | split; [ reflexivity | ] ].
    left. exact Hrel.
  - (* No partial application: the call gives the code as many groups of
       arguments as it has parameters at least. *)
    exfalso. pose proof (shape_partial_fewer _ _ _ _ _ _ Hshape) as Hlt.
    destruct kind0 as [id | | ids].
    + exact (Hnd id eq_refl).
    + pose proof (Hfew eq_refl) as Hle. rewrite Hlen in Hlt. lia.
    + apply andb_true_iff in Hexp as [_ Hkf0].
      unfold known_arity_full in Hkf0. rewrite Hcc in Hkf0.
      destruct ra0 as [ | a0 ra0]; [ discriminate Hkf0 | ].
      apply andb_true_iff in Hkf0 as [_ Hl]. apply Nat.eqb_eq in Hl.
      rewrite Hl in Hlt. lia.
Qed.

Lemma never_closure_answered (cs : code_shape) (cl : value)
    (kind0 : call_kind) (vs0 : list value) (ra0 rta : arity)
    (c c' e e' : cont_value) (S S' : static_env) (rd : read_record) :
  (∀ id : code_id, kind0 <> Direct id) ->
  (∀ (called : code_id) (slots : list (value_slot * value))
     (cs' : code_shape),
     closure_of S cl = Some (called, slots) -> CS called = Some cs' ->
     NR called = true ∧ cs_keeps cs' = true
     ∧ Forall (fun o => o = Psh_plain) (cs_params cs')
     ∧ fits (cs_exn cs') (cs_exn cs)
     ∧ (known_arity_kind kind0 = false ->
        length (cs_params_arity cs') <= length ra0)) ->
  cont_rel (Kshape [cs_exn cs] [Value] false) e e' ->
  statics_rel S S' ->
  call_answers
    (run_call (fun p => apply_cont_value c [p] S empty_heap rd)
       (shape_of_closure_call S cl kind0 vs0 ra0 rta) rta c e S empty_heap rd)
    (run_call (fun p => apply_cont_value c' [p] S' empty_heap rd)
       (shape_of_closure_call S' cl kind0 vs0 ra0 rta) rta c' e' S'
       empty_heap rd).
Proof.
  exact (never_closure_answered_hp empty_heap cs cl kind0 vs0 ra0 rta c c' e
           e' S S' rd).
Qed.

(* A call whose code is not known that never returns ([never_rel]), where
   the flow of the first run is as [RCH] says: the code of the closure
   called is of [NR], and is entered in related states whatever the
   frames of the two runs. *)
Lemma never_call_answered_hp (hp0 : heap) (ap ap' : apply_expr)
    (cs : code_shape)
    (vars vars' : env) (conts conts' : cont_env) (S S' : static_env)
    (rd : read_record) :
  never_rel M dead CS NR RCH ap ap' cs ->
  env_rel2 M dead vars vars' ->
  (∀ extra : list value,
     eval_simples vars (exn_extra_simples ap) = Some extra ->
     ∃ extra' : list value,
       eval_simples vars' (exn_extra_simples ap') = Some extra'
       ∧ cont_rel (Kshape [cs_exn cs] [Value] false)
           (with_extra_args (resolve (ap_exn_continuation ap) conts) extra)
           (with_extra_args (resolve (ap_exn_continuation ap') conts')
              extra')) ->
  statics_rel S S' ->
  flow_ok (State (Apply ap) vars conts S hp0 rd) ->
  call_answers (step (State (Apply ap) vars conts S hp0 rd))
    (step (State (Apply ap') vars' conts' S' hp0 rd)).
Proof.
  intros (Hkind & (f & Hcal & Hnd & Htg) & Hcallee & Hcplain & Hpl & Hargs
          & Haa & Haa' & Hra & Hra' & Hexn_eq)
    Hvars Hexn Hst Hflow.
  rewrite !step_apply.
  rewrite Hcallee, <- (plain_simple2_eval M dead vars vars' _ Hvars Hcplain).
  destruct (eval_simple vars (ap_callee ap)) as [callee | ] eqn:Hcv;
    [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs;
    [ | exact I ].
  destruct (args_vrel M dead _ _ _ Hargs vars vars' vs Hvars Hvs)
    as (vs' & Hvs' & Hv).
  rewrite Hvs'.
  assert (Hvv : vs' = vs) by exact (vrel_plain_eq _ _ _ Hv Hpl).
  subst vs'.
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ] eqn:Hex;
    [ | exact I ].
  destruct (Hexn extra eq_refl) as (extra' & Hex' & Hexc).
  rewrite Hex'.
  rewrite Hkind, Haa', <- Haa, Hra', <- Hra.
  pose proof Hcv as Hcv'. rewrite Hcal in Hcv'.
  assert (Hfl : ∀ (id : code_id) (slots : list (value_slot * value)),
            (closure_of S callee = Some (id, slots) -> RCH true f id)
            ∧ (closure_of S (called_closure callee) = Some (id, slots) ->
               RCH false f id))
    by (intros id slots;
        exact (Hflow ap f callee id slots eq_refl Hcal Hcv')).
  unfold call_function.
  destruct (ap_call_kind ap) as [id | | ids] eqn:Hk.
  - exfalso. exact (Hnd id eq_refl).
  - (* A call of unknown arity: the closure of a partial application, or the
       value. *)
    cbn [known_arity_kind] in Htg.
    unfold shape_of_call.
    destruct (partial_application_of callee) as [[[cl applied] aa] | ]
      eqn:Hpa.
    + destruct (ap_args_arity ap) as [ | g ra] eqn:Hra0; [ exact I | ].
      destruct (kinds_eqb _ _); [ | exact I ].
      apply (never_closure_answered_hp hp0 cs);
        [ intros id H; discriminate H | | exact Hexc | exact Hst ].
      intros called slots cs' Hclo Hcs'.
      assert (Hrch : RCH false f called)
        by (apply (proj2 (Hfl called slots)); unfold called_closure;
            rewrite Hpa; exact Hclo).
      destruct (Htg called cs' Hrch Hcs') as (H1 & H2 & H3 & H4 & H5).
      split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
      split; [ exact H4 | ]. intros _.
      pose proof (H5 eq_refl) as Hle. rewrite <- Haa in Hle.
      rewrite length_app. lia.
    + apply (never_closure_answered_hp hp0 cs);
        [ intros id H; discriminate H | | exact Hexc | exact Hst ].
      intros called slots cs' Hclo Hcs'.
      assert (Hrch : RCH false f called)
        by (apply (proj2 (Hfl called slots)); unfold called_closure;
            rewrite Hpa; exact Hclo).
      destruct (Htg called cs' Hrch Hcs') as (H1 & H2 & H3 & H4 & H5).
      split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
      split; [ exact H4 | ]. intros _. rewrite Haa. exact (H5 eq_refl).
  - (* A call of known arity: a full call of the closure. *)
    cbn [known_arity_kind] in Htg.
    assert (Hsc : ∀ S0 : static_env,
              shape_of_call S0 callee (Indirect_known_arity ids) vs
                (ap_args_arity ap) (ap_return_arity ap)
              = shape_of_closure_call S0 callee (Indirect_known_arity ids) vs
                  (ap_args_arity ap) (ap_return_arity ap))
      by (intros S0; unfold shape_of_call;
          destruct (partial_application_of callee) as [[[? ?] ?] | ];
          reflexivity).
    rewrite !Hsc.
    apply (never_closure_answered_hp hp0 cs);
      [ intros id H; discriminate H | | exact Hexc | exact Hst ].
    intros called slots cs' Hclo Hcs'.
    destruct (Htg called cs' (proj1 (Hfl called slots) Hclo) Hcs')
      as (H1 & H2 & H3 & H4 & _).
    split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
    split; [ exact H4 | ]. intros H. discriminate H.
Qed.

Lemma never_call_answered (ap ap' : apply_expr) (cs : code_shape)
    (vars vars' : env) (conts conts' : cont_env) (S S' : static_env)
    (rd : read_record) :
  never_rel M dead CS NR RCH ap ap' cs ->
  env_rel2 M dead vars vars' ->
  (∀ extra : list value,
     eval_simples vars (exn_extra_simples ap) = Some extra ->
     ∃ extra' : list value,
       eval_simples vars' (exn_extra_simples ap') = Some extra'
       ∧ cont_rel (Kshape [cs_exn cs] [Value] false)
           (with_extra_args (resolve (ap_exn_continuation ap) conts) extra)
           (with_extra_args (resolve (ap_exn_continuation ap') conts')
              extra')) ->
  statics_rel S S' ->
  flow_ok (State (Apply ap) vars conts S empty_heap rd) ->
  call_answers (step (State (Apply ap) vars conts S empty_heap rd))
    (step (State (Apply ap') vars' conts' S' empty_heap rd)).
Proof.
  exact (never_call_answered_hp empty_heap ap ap' cs vars vars' conts conts'
           S S' rd).
Qed.

(* The value of a partial application that a state of [pa_inv] holds
   has a group of arguments at least. *)
Lemma pa_inv_partial_groups (s : state) (x : simple) (cl : value)
    (applied : list value) (aa : arity) :
  pa_inv s ->
  eval_simple (state_vars s) x = Some (Value_partial_application cl applied aa)
  -> 1 <= length aa.
Proof.
  intros Hinv Hx.
  pose proof (pa_inv_eval_simple s x _ Hinv Hx) as Hok.
  apply pa_ok_partial in Hok as (_ & _ & _ & Hne).
  destruct aa as [ | a aa]; [ exact (False_ind _ (Hne eq_refl)) | ].
  cbn [length]. lia.
Qed.

(* [never_call_answered_hp] for [never_rel2]: a partial application that
   the callee holds, the closure of whose code the flow never brings to
   it, holds a group of arguments at least ([pa_inv]). *)
Lemma never_call_answered2_hp (hp0 : heap) (ap ap' : apply_expr)
    (cs : code_shape)
    (vars vars' : env) (conts conts' : cont_env) (S S' : static_env)
    (rd : read_record) :
  never_rel2 M dead CS NR RCH ap ap' cs ->
  env_rel2 M dead vars vars' ->
  (∀ extra : list value,
     eval_simples vars (exn_extra_simples ap) = Some extra ->
     ∃ extra' : list value,
       eval_simples vars' (exn_extra_simples ap') = Some extra'
       ∧ cont_rel (Kshape [cs_exn cs] [Value] false)
           (with_extra_args (resolve (ap_exn_continuation ap) conts) extra)
           (with_extra_args (resolve (ap_exn_continuation ap') conts')
              extra')) ->
  statics_rel S S' ->
  pa_inv (State (Apply ap) vars conts S hp0 rd) ->
  flow_ok (State (Apply ap) vars conts S hp0 rd) ->
  call_answers (step (State (Apply ap) vars conts S hp0 rd))
    (step (State (Apply ap') vars' conts' S' hp0 rd)).
Proof.
  intros (Hkind & (f & Hcal & Hnd & Htg) & Hcallee & Hcplain & Hpl & Hargs
          & Haa & Haa' & Hra & Hra' & Hexn_eq)
    Hvars Hexn Hst Hinv Hflow.
  rewrite !step_apply.
  rewrite Hcallee, <- (plain_simple2_eval M dead vars vars' _ Hvars Hcplain).
  destruct (eval_simple vars (ap_callee ap)) as [callee | ] eqn:Hcv;
    [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs;
    [ | exact I ].
  destruct (args_vrel M dead _ _ _ Hargs vars vars' vs Hvars Hvs)
    as (vs' & Hvs' & Hv).
  rewrite Hvs'.
  assert (Hvv : vs' = vs) by exact (vrel_plain_eq _ _ _ Hv Hpl).
  subst vs'.
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ] eqn:Hex;
    [ | exact I ].
  destruct (Hexn extra eq_refl) as (extra' & Hex' & Hexc).
  rewrite Hex'.
  rewrite Hkind, Haa', <- Haa, Hra', <- Hra.
  pose proof Hcv as Hcv'. rewrite Hcal in Hcv'.
  assert (Hfl : ∀ (id : code_id) (slots : list (value_slot * value)),
            (closure_of S callee = Some (id, slots) -> RCH true f id)
            ∧ (closure_of S (called_closure callee) = Some (id, slots) ->
               RCH false f id))
    by (intros id slots;
        exact (Hflow ap f callee id slots eq_refl Hcal Hcv')).
  unfold call_function.
  destruct (ap_call_kind ap) as [id | | ids] eqn:Hk.
  - exfalso. exact (Hnd id eq_refl).
  - (* A call of unknown arity: the closure of a partial application, or the
       value. *)
    cbn [known_arity_kind] in Htg.
    unfold shape_of_call.
    destruct (partial_application_of callee) as [[[cl applied] aa] | ]
      eqn:Hpa.
    + assert (Hge : 1 <= length aa).
      { destruct callee; try discriminate Hpa.
        injection Hpa as -> -> ->.
        exact (pa_inv_partial_groups _ _ cl applied aa Hinv Hcv). }
      destruct (ap_args_arity ap) as [ | g ra] eqn:Hra0; [ exact I | ].
      destruct (kinds_eqb _ _); [ | exact I ].
      apply (never_closure_answered_hp hp0 cs);
        [ intros id H; discriminate H | | exact Hexc | exact Hst ].
      intros called slots cs' Hclo Hcs'.
      assert (Hrch : RCH false f called)
        by (apply (proj2 (Hfl called slots)); unfold called_closure;
            rewrite Hpa; exact Hclo).
      destruct (Htg called cs' Hrch Hcs') as (H1 & H2 & H3 & H4 & H5).
      split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
      split; [ exact H4 | ]. intros _.
      rewrite <- Haa in H5. rewrite length_app.
      destruct (H5 eq_refl) as [Hle | [_ Hle]]; lia.
    + apply (never_closure_answered_hp hp0 cs);
        [ intros id H; discriminate H | | exact Hexc | exact Hst ].
      intros called slots cs' Hclo Hcs'.
      assert (Hrch : RCH false f called)
        by (apply (proj2 (Hfl called slots)); unfold called_closure;
            rewrite Hpa; exact Hclo).
      assert (Hrcht : RCH true f called)
        by exact (proj1 (Hfl called slots) Hclo).
      destruct (Htg called cs' Hrch Hcs') as (H1 & H2 & H3 & H4 & H5).
      split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
      split; [ exact H4 | ]. intros _. rewrite Haa.
      destruct (H5 eq_refl) as [Hle | [Hn _]];
        [ exact Hle | exact (False_ind _ (Hn Hrcht)) ].
  - (* A call of known arity: a full call of the closure. *)
    cbn [known_arity_kind] in Htg.
    assert (Hsc : ∀ S0 : static_env,
              shape_of_call S0 callee (Indirect_known_arity ids) vs
                (ap_args_arity ap) (ap_return_arity ap)
              = shape_of_closure_call S0 callee (Indirect_known_arity ids) vs
                  (ap_args_arity ap) (ap_return_arity ap))
      by (intros S0; unfold shape_of_call;
          destruct (partial_application_of callee) as [[[? ?] ?] | ];
          reflexivity).
    rewrite !Hsc.
    apply (never_closure_answered_hp hp0 cs);
      [ intros id H; discriminate H | | exact Hexc | exact Hst ].
    intros called slots cs' Hclo Hcs'.
    destruct (Htg called cs' (proj1 (Hfl called slots) Hclo) Hcs')
      as (H1 & H2 & H3 & H4 & _).
    split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
    split; [ exact H4 | ]. intros H. discriminate H.
Qed.

(* The second run steps into the call through its wrapper, the first
   into the call: both then at related calls. *)
Lemma main_answered (s t : state) :
  related_main s t -> pa_inv s -> flow_ok s ->
  step_over_ok OV s -> step_rem_ok REM s ->
  answered R eq measure s t.
Proof.
  intros Hrm Hinv0 Hflow0 Hover0 Hrem0.
  destruct s as [p vars conts statics hp0 rcd],
    t as [q vars' conts' statics' hp' rcd'].
  assert (Hinv : ∀ e : expr, pa_inv (State e vars conts statics hp0 rcd))
    by (intros e; exact Hinv0).
  clear Hinv0.
  destruct Hrm
    as (K & Hub & Hvars & Hconts & Hst & Hhp & Hrcd & HGK & HIE & HFV).
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst hp' rcd'. unfold answered. revert Hconts Hflow0 Hover0 Hrem0.
  destruct Hub as [K x kind d body body' Hx Hd Hnh Hbody
    | K x d fields ls body body' Hfields Hxf Hl Hoff Hbody
    | K x y fields fields_y pairs body body' Hfields Hxf Hy Hne Hl Hbody
    | K x kind d f s y fields fields_y nested pairs body body' Hfields Hxf Hread
        Hs Hy Hne Hin Hl Hbody
    | K x kind d f s y v fields body body' Hx Hread Hs Hfields Hin Hbody
    | K bindings bindings' body body' Hbindings Hbody
    | K k sh ps ps' md md' h h' body body' Hps Hmd Hmd' Hh Hbody Hsk'
    | K S handlers handlers' body body' Hhandlers Hstat Hbody
    | K ac ac' Hac
    | K scrutinee arms arms' Hscrutinee Harms
    | K
    | K ap ap' cs k sh Hcall Hexn Hk Hk' Hlk Hfits
    | K ap ap' cs k sh w wps wmd wargs Hcall Hexn Hk Hw Hwe Hlk Hok
    | K ap ap' cs k sh KS wc cps cmd cargs w wps wmd wargs Hcall Hexn Hwc Hw
        Hwce Hwe Hlk Hcmd Hok
    | K ap ap' cs id w wps wmd Hcall Hexn Hkind Hcs Hnr Hw Hwe
    | K ap ap' cs id wc cps cmd k cargs w wps wmd Hcall Hexn Hkind Hcs Hnr
        Hwc Hw Hwce Hwe
    | K k h body body' Hbody
    | K ap ap' cs w wps wmd Hnev Hexn Hw Hwe
    | K x kind d body body' Hx Hd Hbody
    | K ap ap' cs w wps wmd Hnev Hexn Hw Hwe ];
    intros Hconts Hflow0 Hover0 Hrem0.
  - (* A [Let] of both. *)
    rewrite step_let_exec,
      (named_plain2_exec M dead statics statics' hp0 rcd vars vars' d
         (proj1 Hst) Hvars Hd).
    destruct (exec_named statics' hp0 rcd vars' d)
      as [[[w hp1] rcd1] | ] eqn:Hw; [ | exact I ].
    destruct (kind_eqb (kind_of_value w) kind) eqn:Hk; [ | exact I ].
    right. left. eexists.
    split; [ rewrite step_let_exec, Hw, Hk; reflexivity | ].
    left. exists K. split; [ exact Hbody | ].
    split; [ exact (env_rel2_bind M dead _ _ x w Hvars Hx) | ].
    split; [ exact Hconts | split; [ exact Hst | ] ].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact HGK | split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ] ].
  - (* The allocation of an unboxed variable. *)
    rewrite step_let_exec.
    destruct (exec_named statics hp0 rcd vars d) as [[[w hp1] rcd1] | ]
      eqn:Hx; [ | exact I ].
    destruct (exec_named_keeps statics hp0 rcd vars d w hp1 rcd1 Hoff Hx)
      as (-> & ->).
    assert (Hw : ∀ (f : field) (kind : flambda_kind) (s : simple),
              alloc_field d f kind s -> eval_named statics vars d = Some w).
    { intros f kind s Hf.
      exact (proj1 (FlambdaReaperUnboxingRefinesHeapProofs
                    .exec_named_not_reading statics hp0 rcd vars d w hp0 rcd
                      (alloc_field_not_reading d f kind s Hf) Hx)). }
    destruct (kind_eqb (kind_of_value w) Value) eqn:Hk; [ | exact I ].
    destruct (lets_case2 vars vars' x fields w (concat ls) body' conts'
                statics' hp0 rcd Hvars Hfields)
      as (vars1 & Hrun & Hrel).
    + clear -Hl. induction Hl as [ | [f u] l fields ls Hfu _ IH];
        [ reflexivity | ].
      cbn [concat]. rewrite map_app, IH. unfold leaf_variables.
      rewrite leaves_cons, map_app. f_equal.
      destruct u as [v | nested]; cbn [alloc_entry2] in Hfu.
      * destruct Hfu as (kind & s & -> & _). reflexivity.
      * destruct Hfu as (b & fb & pairs & _ & _ & _ & Hpairs & ->).
        rewrite pairs_lets_variables.
        destruct (pairs_spec _ _ _ _ Hpairs) as (_ & _ & Hc & _).
        rewrite Hc. reflexivity.
    + intros v kind s v' Hin Hv' ->.
      destruct (forall2_concat_in _ _ _ _ Hl Hin)
        as ([f u] & l0 & _ & Hent & Hin0).
      destruct u as [v0 | nested]; cbn [alloc_entry2] in Hent.
      * destruct Hent as (kind0 & s0 & -> & _ & Hplain).
        destruct Hin0 as [Heq | []]. injection Heq as <- <- ->.
        simpl in Hplain. apply plain2_iff in Hplain as [Hplain _].
        apply plain_variable_iff in Hplain as [_ Hnot].
        pose proof (field_variables_in M x fields v' Hfields Hv') as Hfv.
        apply among_In in Hfv. rewrite Hfv in Hnot. discriminate.
      * destruct Hent as (b & fb & pairs & _ & Hb & Hxb & Hpairs & ->).
        apply in_pairs_lets in Hin0 as (v'' & Heq & Hin').
        injection Heq as <-.
        destruct (pairs_spec _ _ _ _ Hpairs) as (Ha & _).
        destruct (Ha v v' kind Hin') as (p & _ & Hp').
        exact (leaves_apart M M_distinct b x fb fields v' Hb Hfields
                 (not_eq_sym Hxb) (upath_leaf_in fb p v' kind Hp') Hv').
    + intros v kind s Hin.
      destruct (forall2_concat_in _ _ _ _ Hl Hin)
        as ([f u] & l0 & _ & Hent & Hin0).
      destruct u as [v0 | nested]; cbn [alloc_entry2] in Hent.
      * destruct Hent as (kind0 & s0 & -> & Hf & Hplain).
        destruct Hin0 as [Heq | []]. injection Heq as <- <- <-.
        destruct (alloc_field_eval statics vars d w f kind0 s0 (Hw _ _ _ Hf) Hf)
          as (w' & Hs & _ & Hkw).
        exists w'. split; [ | exact Hkw ].
        rewrite <- (plain_simple2_eval M dead vars vars' s0 Hvars Hplain).
        exact Hs.
      * destruct Hent as (b & fb & pairs & Hf & Hb & Hxb & Hpairs & ->).
        destruct (alloc_field_eval statics vars d w f Value (Var b)
                    (Hw _ _ _ Hf) Hf)
          as (wb & Hs & _ & _).
        simpl in Hs.
        destruct (pairs_hold vars' nested fb wb pairs Hpairs
                    (proj2 Hvars b fb wb Hb Hs))
          as (_ & Hseconds & _).
        apply in_pairs_lets in Hin0 as (v' & -> & Hin').
        destruct (Hseconds v v' kind Hin') as [_ (w' & Hl' & Hk')].
        exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k Hpath.
      apply upath_unboxed_inv in Hpath as (f & u & p0 & -> & Hfu & Hp0).
      destruct (forall2_in_both _ _ _ _ Hl Hfu) as (l0 & Hl0 & Hent).
      destruct u as [v0 | nested]; cbn [alloc_entry2] in Hent.
      * apply upath_not_unboxed_inv in Hp0 as (-> & -> & ->).
        destruct Hent as (kind0 & s0 & -> & Hf & Hplain).
        pose proof (alloc_field_kind d f kind0 s0 Hf) as Hk0. subst kind0.
        destruct (alloc_field_eval statics vars d w f (field_kind f) s0
                    (Hw _ _ _ Hf) Hf)
          as (w' & Hs & Hfw & _).
        exists s0, w'. split; [ exact (in_concat_of _ _ _ Hl0 (or_introl
                                                       eq_refl)) | ].
        split; [ rewrite <- (plain_simple2_eval M dead vars vars' s0 Hvars
                               Hplain);
                 exact Hs | ].
        cbn [path_value]. rewrite Hfw. reflexivity.
      * destruct Hent as (b & fb & pairs & Hf & Hb & Hxb & Hpairs & ->).
        destruct (alloc_field_eval statics vars d w f Value (Var b)
                    (Hw _ _ _ Hf) Hf)
          as (wb & Hs & Hfw & _).
        simpl in Hs.
        destruct (pairs_hold vars' nested fb wb pairs Hpairs
                    (proj2 Hvars b fb wb Hb Hs))
          as (_ & _ & Hpaths).
        destruct (Hpaths p0 v k (upath_unboxed_kind _ Value _ _ _ _ Hp0))
          as (v' & w' & Hin' & Hl' & Hpw).
        exists (Var v'), w'.
        split; [ exact (in_concat_of _ _ _ Hl0
                          (pairs_in_lets pairs v v' k Hin')) | ].
        split; [ exact Hl' | ]. cbn [path_value]. rewrite Hfw. exact Hpw.
    + apply (run_answer R _ _ _ _ (length (concat ls)) Hrun).
      * left. exists K.
        cbn [state_expr state_vars state_conts state_statics state_heap
             state_reads].
        split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | ] ].
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ exact HGK | ].
        split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ].
      * intros _. unfold measure. simpl. lia.
  - (* An alias of an unboxed variable. *)
    rewrite step_let_simple. cbn [eval_simple].
    destruct (lookup y vars) as [w | ] eqn:Hw; [ | exact I ].
    destruct (kind_eqb (kind_of_value w) Value) eqn:Hk; [ | exact I ].
    destruct (pairs_hold vars' fields fields_y w pairs Hl
                (proj2 Hvars y fields_y w Hy Hw))
      as (Hfirsts & Hseconds & Hpaths).
    destruct (lets_case2 vars vars' x fields w (pairs_lets pairs) body' conts'
                statics' hp0 rcd Hvars Hfields)
      as (vars1 & Hrun & Hrel).
    + rewrite pairs_lets_variables. exact Hfirsts.
    + intros v kind s v' Hin Hv' ->.
      apply in_pairs_lets in Hin as (v'' & Heq & Hin). injection Heq as <-.
      destruct (Hseconds v v' kind Hin) as [Hleaf _].
      exact (leaves_apart M M_distinct y x fields_y fields v' Hy Hfields
               (not_eq_sym Hne) Hleaf Hv').
    + intros v kind s Hin.
      apply in_pairs_lets in Hin as (v' & -> & Hin).
      destruct (Hseconds v v' kind Hin) as [_ (w' & Hl' & Hk')].
      exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k Hpath.
      destruct (Hpaths p v k Hpath) as (v' & w' & Hin & Hl' & Hpw).
      exists (Var v'), w'.
      split; [ exact (pairs_in_lets pairs v v' k Hin) | ].
      split; [ exact Hl' | exact Hpw ].
    + apply (run_answer R _ _ _ _ (length (pairs_lets pairs)) Hrun).
      * left. exists K.
        cbn [state_expr state_vars state_conts state_statics state_heap
             state_reads].
        split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | ] ].
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ exact HGK | ].
        split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ].
      * intros _. unfold measure. simpl. lia.
  - (* The load of a field unboxed in turn. *)
    rewrite step_let_exec.
    destruct (exec_named statics hp0 rcd vars d) as [[[r hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (FlambdaReaperUnboxingRefinesHeapProofs.read_exec statics hp0 rcd
                vars d f s r hp1 rcd1 Hread Hxr)
      as (-> & -> & Hre).
    destruct (kind_eqb (kind_of_value r) Value) eqn:Hk; [ | exact I ].
    destruct Hre as (w0 & Hw0 & Hnc & Hfield).
    destruct Hs as [-> | (k & ->)];
      [ | simpl in Hw0; injection Hw0 as <-; exfalso; exact (Hnc _ eq_refl) ].
    simpl in Hw0.
    pose proof (fields_hold_nested vars' fields_y nested f w0 r
                  (proj2 Hvars y fields_y w0 Hy Hw0) Hin Hfield) as Hhold.
    destruct (pairs_hold vars' fields nested r pairs Hl Hhold)
      as (Hfirsts & Hseconds & Hpaths).
    destruct (lets_case2 vars vars' x fields r (pairs_lets pairs) body' conts'
                statics' hp0 rcd Hvars Hfields)
      as (vars1 & Hrun & Hrel).
    + rewrite pairs_lets_variables. exact Hfirsts.
    + intros v kind0 s v' Hin0 Hv' ->.
      apply in_pairs_lets in Hin0 as (v'' & Heq & Hin0).
      injection Heq as <-.
      destruct (Hseconds v v' kind0 Hin0) as [Hleaf _].
      exact (leaves_apart M M_distinct y x fields_y fields v' Hy Hfields
               (not_eq_sym Hne)
               (leaves_unboxed_in Value fields_y f (Unboxed nested) v' Hin
                  Hleaf)
               Hv').
    + intros v kind0 s Hin0.
      apply in_pairs_lets in Hin0 as (v' & -> & Hin0).
      destruct (Hseconds v v' kind0 Hin0) as [_ (w' & Hl' & Hk')].
      exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k0 Hpath.
      destruct (Hpaths p v k0 Hpath) as (v' & w' & Hin0 & Hl' & Hpw).
      exists (Var v'), w'.
      split; [ exact (pairs_in_lets pairs v v' k0 Hin0) | ].
      split; [ exact Hl' | exact Hpw ].
    + apply (run_answer R _ _ _ _ (length (pairs_lets pairs)) Hrun).
      * left. exists K.
        cbn [state_expr state_vars state_conts state_statics state_heap
             state_reads].
        split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | ] ].
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ exact HGK | ].
        split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ].
      * intros _. unfold measure. simpl. lia.
  - (* A read of a field. *)
    rewrite step_let_exec.
    destruct (exec_named statics hp0 rcd vars d) as [[[r hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (FlambdaReaperUnboxingRefinesHeapProofs.read_exec statics hp0 rcd
                vars d f s r hp1 rcd1 Hread Hxr)
      as (-> & -> & Hre).
    destruct (kind_eqb (kind_of_value r) kind) eqn:Hk; [ | exact I ].
    destruct Hre as (w0 & Hw0 & Hnc & Hfield).
    destruct Hs as [-> | (k & ->)];
      [ | simpl in Hw0; injection Hw0 as <-; exfalso; exact (Hnc _ eq_refl) ].
    simpl in Hw0.
    assert (Hp : upath Value (Unboxed fields) [f] v (field_kind f))
      by (econstructor; [ exact Hin | constructor ]).
    destruct (proj2 Hvars y fields w0 Hfields Hw0 [f] v _ Hp)
      as (w' & Hpw & Hv & _).
    cbn [path_value] in Hpw.
    destruct (field_value f w0) as [w1 | ] eqn:Hfw; [ | discriminate Hpw ].
    injection Hpw as <-.
    rewrite <- (Hfield w1 eq_refl) in Hv.
    right. left. eexists. split.
    + rewrite step_let_simple. cbn [eval_simple]. rewrite Hv, Hk.
      reflexivity.
    + left. exists K. split; [ exact Hbody | ].
      split; [ exact (env_rel2_bind M dead _ _ x r Hvars Hx) | ].
      split; [ exact Hconts | split; [ exact Hst | ] ].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact HGK | split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ] ].
  - (* A [Let_static]. *)
    rewrite step_let_static.
    destruct (eval_static_bindings vars bindings statics) as [statics1 | ]
      eqn:Hst1; [ | exact I ].
    destruct (bindings_eval_rel bindings bindings'
                Hbindings vars vars' statics statics' statics1 Hvars Hst
                (proj2 (IE_static _ _ HIE)) Hst1)
      as (statics1' & Hst1' & Hrel1).
    right. left. eexists.
    split; [ rewrite step_let_static, Hst1'; reflexivity | ].
    left. exists K. split; [ exact Hbody | split; [ exact Hvars | ] ].
    split; [ exact Hconts | split; [ exact Hrel1 | ] ].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact HGK | split; [ exact (proj1 (IE_static _ _ HIE)) | ] ].
    exact (FV_static _ _ _ HFV).
  - (* A non-recursive [Let_cont]. *)
    rewrite step_let_cont_non_recursive. right. left. eexists.
    split; [ rewrite step_let_cont_non_recursive; reflexivity | ].
    destruct (IE_let_cont k (map fst ps) md h body HIE)
      as (HRk & HIEh & HIEb).
    destruct (FV_let_cont k (map fst ps) md h body K
                (Kshape sh (map snd ps) true) HFV)
      as [HFVh HFVb].
    left. exists ((k, Kshape sh (map snd ps) true) :: K).
    split; [ exact Hbody | split; [ exact Hvars | ] ].
    split; [ | split; [ exact Hst | ] ].
    2: { split; [ reflexivity | split; [ reflexivity | ] ].
         split; [ exact (GK_cons K k _ HRk HGK) | ].
         split; [ exact HIEb | exact HFVb ]. }
    constructor; [ | exact Hconts ].
    apply (cont_rel_closure
             (Kshape sh (map snd ps) true) sh ps ps' md md' h h' vars vars' K
             []
             conts conts' [] [] Hps (transport_refl sh _) Hmd Hmd' eq_refl Hh
             Hvars Hconts (uc_handlers_nil M dead CS NR RCH OV REM K) Hsk'
             HGK HIEh IR_nil HFVh (FVR_nil _)).
  - (* A recursive [Let_cont]. *)
    rewrite step_let_cont_recursive.
    destruct (handlers_bind_statics handlers) eqn:Hb; [ exact I | ].
    right. left. eexists.
    split.
    { rewrite step_let_cont_recursive.
      rewrite (impl_false _ _ Hstat eq_refl). reflexivity. }
    destruct (IE_let_cont_rec handlers body HIE) as [HIR HIEb].
    destruct (FV_let_cont_rec handlers body K S
                (uc_handlers_keys _ _ _ _ Hhandlers) HFV)
      as [HFVb HFVR].
    left. exists (S ++ K). split; [ exact Hbody | split; [ exact Hvars | ] ].
    split; [ apply rec_closures_rel2; assumption | ].
    split; [ exact Hst | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ exact (GK_rec _ K S handlers handlers' Hhandlers HIR HGK) | ].
    split; [ exact HIEb | exact HFVb ].
  - (* An [Apply_cont]. *)
    destruct Hac as (Hk & Htrap & Hargs & Hnv).
    apply pending_answered; [ | exact Hover0 | exact Hrem0 ].
    destruct (resolve_rel2
        K conts conts' (ac_continuation ac)
                Hconts)
      as [(HK & Hc & Hc') | [(ksh & HK & Hc) | HK]];
      [ | | exfalso; exact (Hnv HK) ].
    + exists ac, ac', (Kshape [] [] false).
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads].
      split; [ reflexivity | split; [ reflexivity | split; [ exact Hk | ] ] ].
      split; [ rewrite Hk, Hc, Hc'; apply cont_rel_outer;
               [ constructor | reflexivity ] | ].
      split; [ | split; [ exact Hst | repeat split ] ].
      unfold kshape_at in Hargs. rewrite HK in Hargs.
      intros vs Hvs. exact (args_vrel M dead _ _ _ Hargs vars vars' vs Hvars
                              Hvs).
    + exists ac, ac', ksh.
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads].
      split; [ reflexivity | split; [ reflexivity | split; [ exact Hk | ] ] ].
      split; [ rewrite Hk; exact Hc | ].
      split; [ | split; [ exact Hst | repeat split ] ].
      unfold kshape_at in Hargs. rewrite HK in Hargs.
      intros vs Hvs. exact (args_vrel M dead _ _ _ Hargs vars vars' vs Hvars
                              Hvs).
  - (* A [Switch]. *)
    rewrite step_switch,
      (plain_simple2_eval M dead vars vars' scrutinee Hvars Hscrutinee).
    destruct (eval_simple vars' scrutinee) as [w | ] eqn:Hw; [ | exact I ].
    destruct (naked_immediate_of_value w) as [i | ] eqn:Hi; [ | exact I ].
    destruct (find_arm i arms) as [ac | ] eqn:Harm; [ | exact I ].
    destruct (find_arm_rel2 K i arms arms' Harms ac Harm)
      as (ac' & Harm' & Hac).
    right. left. eexists.
    split; [ rewrite step_switch, Hw, Hi, Harm'; reflexivity | ].
    left. exists K. split; [ constructor; exact Hac | ].
    split; [ exact Hvars | split; [ exact Hconts | ] ].
    split; [ exact Hst | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ exact HGK | split; [ exact (IE_leaf (Apply_cont ac) I) | ] ].
    exact (FV_arm _ _ i ac K HFV Harm).
  - rewrite step_invalid. exact I.
  - (* A call, without wrappers. *)
    assert (Hc : related_call
                   (State (Apply ap) vars conts statics hp0 rcd)
                   (State (Apply ap') vars' conts' statics' hp0 rcd)).
    { exists ap, ap', cs.
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hcall | split; [ exact Hvars | ] ].
      split.
      - left. rewrite Hk, Hk'.
        destruct (resolve_rel2 K conts conts' k Hconts)
          as [(HK & _) | [(ksh & HK & Hck) | HK]]; rewrite Hlk in HK;
          [ discriminate HK | | unfold never_ksh in HK; congruence ].
        injection HK as <-. exact (cont_rel_refit _ _ _ true _ _ Hck Hfits).
      - destruct Hcall as (_ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
        split; [ | split; [ exact Hst | repeat split ] ].
        intros extra Hextra. rewrite Hexn_eq.
        exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
                 extra Hextra). }
    exact (call_answers_answered _ _
             (call_answered _ _ Hc (Hinv _) Hflow0 Hover0 Hrem0)).
  - (* A call through a wrapper of the second run. *)
    pose proof Hcall as (_ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    assert (Hc : related_call
                   (State (Apply ap) vars conts statics hp0 rcd)
                   (State (Apply ap') vars'
                      ((w, wrapper_closure wps wmd k wargs vars' conts')
                       :: conts')
                      statics' hp0 rcd)).
    { exists ap, ap', cs.
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hcall | ].
      split; [ exact Hvars | ].
      split.
      - left. rewrite Hk, Hw, resolve_head.
        destruct (resolve_rel2 K conts conts' k Hconts)
          as [(HK & _) | [(ksh & HK & Hck) | HK]]; rewrite Hlk in HK;
          [ discriminate HK | | unfold never_ksh in HK; congruence ].
        injection HK as <-.
        exact (cont_rel_wrap_u
            _ _ _ _ _ _ _ _ _ _ _ Hck Hok).
      - split; [ | split; [ exact Hst | repeat split ] ].
        intros extra Hextra.
        rewrite Hexn_eq, resolve_other
          by (intros Heq; exact (Hwe (eq_sym Heq))).
        exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
                 extra Hextra). }
    pose proof (call_answered _ _ Hc (Hinv _) Hflow0 Hover0 Hrem0) as Hans.
    unfold call_answers in Hans.
    destruct (step (State (Apply ap) vars conts statics hp0 rcd))
      as [s1 | k0 ws hp rd1 | ]; [ | destruct Hans | exact I ].
    destruct Hans as (t0 & n & t1 & Ht0 & Hn & Hrel).
    right. right. right. exists t1, n.
    split; [ | exact Hrel ].
    rewrite run_succ. unfold wrap. rewrite step_let_cont_non_recursive.
    unfold wrapper_closure in Ht0. rewrite run_succ, Ht0. exact Hn.
  - (* A call through wrappers of both runs. *)
    pose proof Hcall as (_ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    unfold wrap. rewrite step_let_cont_non_recursive.
    right. left. eexists. split; [ rewrite step_let_cont_non_recursive;
                                   reflexivity | ].
    right. left. exists ap, ap', cs.
    cbn [state_expr state_vars state_conts state_statics state_heap
         state_reads].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hcall | ].
    split; [ exact Hvars | ].
    split.
    + left. rewrite Hwc, Hw, !resolve_head.
      destruct (resolve_rel2 K conts conts' k Hconts)
        as [(HK & _) | [(ksh & HK & Hck) | HK]]; rewrite Hlk in HK;
        [ discriminate HK | | unfold never_ksh in HK; congruence ].
      injection HK as <-. rewrite <- Hcmd.
      exact (cont_rel_wrap_both _ _ _ _ _ _ _ _ _ _
               _ _ _ _ _ Hck Hok (HGK k _ Hlk) (IE_wrap _ _ _ _ _ _ HIE)).
    + split; [ | split; [ exact Hst | repeat split ] ].
      intros extra Hextra.
      rewrite Hexn_eq, !resolve_other
        by (intros Heq; first [ exact (Hwe (eq_sym Heq))
                              | exact (Hwce (eq_sym Heq)) ]).
      exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
               extra Hextra).
  - (* A call of code that never returns, made one that never returns by
       the second run: its frames are not related. *)
    pose proof Hcall as (_ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    assert (Hc : related_call
                   (State (Apply ap) vars conts statics hp0 rcd)
                   (State (Apply ap') vars'
                      ((w, Closure (Handler wps wmd Invalid) vars' conts' [])
                       :: conts')
                      statics' hp0 rcd)).
    { exists ap, ap', cs.
      cbn [state_expr state_vars state_conts state_statics state_heap
           state_reads].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hcall | ].
      split; [ exact Hvars | ].
      split; [ right; exists id; split; [ exact Hkind | ];
               split; [ exact Hcs | exact Hnr ] | ].
      split; [ | split; [ exact Hst | repeat split ] ].
      intros extra Hextra.
      rewrite Hexn_eq, resolve_other
        by (intros Heq; exact (Hwe (eq_sym Heq))).
      exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
               extra Hextra). }
    pose proof (call_answered _ _ Hc (Hinv _) Hflow0 Hover0 Hrem0) as Hans.
    unfold call_answers in Hans.
    destruct (step (State (Apply ap) vars conts statics hp0 rcd))
      as [s1 | k0 ws hp rd1 | ]; [ | destruct Hans | exact I ].
    destruct Hans as (t0 & n & t1 & Ht0 & Hn & Hrel).
    right. right. right. exists t1, n.
    split; [ | exact Hrel ].
    rewrite run_succ, step_let_cont_non_recursive, run_succ, Ht0. exact Hn.
  - (* The same through a wrapper of the first run. *)
    pose proof Hcall as (_ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    unfold wrap. rewrite step_let_cont_non_recursive.
    right. left. eexists. split; [ rewrite step_let_cont_non_recursive;
                                   reflexivity | ].
    right. left. exists ap, ap', cs.
    cbn [state_expr state_vars state_conts state_statics state_heap
         state_reads].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hcall | ].
    split; [ exact Hvars | ].
    split; [ right; exists id; split; [ exact Hkind | ];
             split; [ exact Hcs | exact Hnr ] | ].
    split; [ | split; [ exact Hst | repeat split ] ].
    intros extra Hextra.
    rewrite Hexn_eq, !resolve_other
      by (intros Heq; first [ exact (Hwe (eq_sym Heq))
                            | exact (Hwce (eq_sym Heq)) ]).
    exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
             extra Hextra).
  - (* A handler of the first run alone, which no case applies: the
       second run drops it, the first binds it. *)
    rewrite step_let_cont_non_recursive. right. right. left.
    split; [ unfold measure; cbn [state_expr spine]; lia | ].
    destruct (IE_let_cont_any k h body HIE) as [HRk HIEb].
    pose proof (FV_let_cont_any k h body K never_ksh HFV) as HFVb.
    left. exists ((k, never_ksh) :: K).
    split; [ exact Hbody | split; [ exact Hvars | ] ].
    split; [ apply conts_rel_never_l; exact Hconts | ].
    split; [ exact Hst | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ exact (GK_cons K k _ HRk HGK) | split; [ exact HIEb | ] ].
    exact HFVb.
  - (* A call whose code is not known that never returns, made one that
       never returns by the second run: the code it enters is of [NR], and
       its frames are not related. *)
    pose proof Hnev as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    pose proof (never_call_answered_hp hp0 ap ap' cs vars vars' conts
                  ((w, Closure (Handler wps wmd Invalid) vars' conts' [])
                   :: conts')
                  statics statics' rcd Hnev Hvars)
      as Hans.
    lapply Hans; [ clear Hans; intros Hans | ].
    2: { intros extra Hextra.
         rewrite Hexn_eq, resolve_other
           by (intros Heq; exact (Hwe (eq_sym Heq))).
         exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
                  extra Hextra). }
    specialize (Hans Hst Hflow0). unfold call_answers in Hans.
    destruct (step (State (Apply ap) vars conts statics hp0 rcd))
      as [s1 | k0 ws hp rd1 | ]; [ | destruct Hans | exact I ].
    destruct Hans as (t0 & n & t1 & Ht0 & Hn & Hrel).
    right. right. right. exists t1, n.
    split; [ | exact Hrel ].
    rewrite run_succ, step_let_cont_non_recursive, run_succ, Ht0. exact Hn.
  - (* A [Let] of both, of a primitive of the heap or not. *)
    rewrite step_let_exec,
      (named_plain2_exec M dead statics statics' hp0 rcd vars vars' d
         (proj1 Hst) Hvars Hd).
    destruct (exec_named statics' hp0 rcd vars' d)
      as [[[w hp1] rcd1] | ] eqn:Hw; [ | exact I ].
    destruct (kind_eqb (kind_of_value w) kind) eqn:Hk; [ | exact I ].
    right. left. eexists.
    split; [ rewrite step_let_exec, Hw, Hk; reflexivity | ].
    left. exists K. split; [ exact Hbody | ].
    split; [ exact (env_rel2_bind M dead _ _ x w Hvars Hx) | ].
    split; [ exact Hconts | split; [ exact Hst | ] ].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact HGK | split; [ exact (IE_let _ _ _ _ HIE) | exact HFV ] ].
  - (* A call whose code is not known that never returns, which may complete
       a partial application: as for [uc_call_ind_never]. *)
    pose proof Hnev as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & Hexn_eq).
    pose proof (never_call_answered2_hp hp0 ap ap' cs vars vars' conts
                  ((w, Closure (Handler wps wmd Invalid) vars' conts' [])
                   :: conts')
                  statics statics' rcd Hnev Hvars)
      as Hans.
    lapply Hans; [ clear Hans; intros Hans | ].
    2: { intros extra Hextra.
         rewrite Hexn_eq, resolve_other
           by (intros Heq; exact (Hwe (eq_sym Heq))).
         exact (exn_rel K conts conts' vars vars' _ ap ap' Hconts Hvars Hexn
                  extra Hextra). }
    specialize (Hans Hst (Hinv _) Hflow0). unfold call_answers in Hans.
    destruct (step (State (Apply ap) vars conts statics hp0 rcd))
      as [s1 | k0 ws hp rd1 | ]; [ | destruct Hans | exact I ].
    destruct Hans as (t0 & n & t1 & Ht0 & Hn & Hrel).
    right. right. right. exists t1, n.
    split; [ | exact Hrel ].
    rewrite run_succ, step_let_cont_non_recursive, run_succ, Ht0. exact Hn.
Qed.

Lemma related2_answered (s t : state) :
  R s t -> pa_inv s -> flow_ok s -> step_over_ok OV s -> step_rem_ok REM s ->
  answered R eq measure s t.
Proof.
  intros [Hm | [Hc | Hp]] Hinv Hflow Hover Hrem.
  - exact (main_answered s t Hm Hinv Hflow Hover Hrem).
  - exact (call_answers_answered s t
             (call_answered s t Hc Hinv Hflow Hover Hrem)).
  - exact (pending_answered s t (pending_drop s t Hp) Hover Hrem).
Qed.

(* [flow_ok] of every state that a state comes to. *)
Definition flow_run (s : state) : Prop :=
  ∀ (n : nat) (s' : state), run n s = Step s' -> flow_ok s'.

(* [step_over_ok] of every state that a state comes to. *)
Definition over_run (s : state) : Prop :=
  ∀ (n : nat) (s' : state), run n s = Step s' -> step_over_ok OV s'.

(* [step_rem_ok] of every state that a state comes to. *)
Definition rem_run (s : state) : Prop :=
  ∀ (n : nat) (s' : state), run n s = Step s' -> step_rem_ok REM s'.

(* The relation with the invariants of the first run. *)
Lemma answered_pa_inv (s t : state) :
  pa_inv s -> flow_run s -> over_run s -> rem_run s ->
  answered R eq measure s t ->
  answered
    (fun s0 t0 =>
       R s0 t0 ∧ pa_inv s0 ∧ flow_run s0 ∧ over_run s0 ∧ rem_run s0)
    eq measure s t.
Proof.
  intros Hinv Hfl Hov Hrm. unfold answered.
  destruct (step s) as [s' | k vs hp rd1 | ] eqn:Hs;
    [ | exact (fun H => H) | exact (fun H => H) ].
  pose proof (pa_inv_step s s' Hinv Hs) as Hinv'.
  assert (Hfl' : flow_run s').
  { intros n s'' Hn. apply (Hfl (S n)). rewrite run_succ, Hs. exact Hn. }
  assert (Hov' : over_run s').
  { intros n s'' Hn. apply (Hov (S n)). rewrite run_succ, Hs. exact Hn. }
  assert (Hrm' : rem_run s').
  { intros n s'' Hn. apply (Hrm (S n)). rewrite run_succ, Hs. exact Hn. }
  intros [H | [(t' & Ht & Hr) | [(Hlt & Hr) | (t' & n & Ht & Hr)]]].
  - left. exact H.
  - right. left. exists t'.
    exact (conj Ht (conj Hr (conj Hinv' (conj Hfl' (conj Hov' Hrm'))))).
  - right. right. left.
    exact (conj Hlt (conj Hr (conj Hinv' (conj Hfl' (conj Hov' Hrm'))))).
  - right. right. right. exists t', n.
    exact (conj Ht (conj Hr (conj Hinv' (conj Hfl' (conj Hov' Hrm'))))).
Qed.

(* The initial states, of terms related with no continuation in scope, of
   which [IE] holds and in which no return continuation of code is free. *)
Lemma related_initial (p q : expr) :
  uc M dead CS NR RCH OV REM [] p q -> IE p -> FV p [] ->
  related2 (State p [] [] empty_static_env empty_heap no_reads)
    (State q [] [] empty_static_env empty_heap no_reads).
Proof.
  intros Huc HIE HFV. left. exists []. split; [ exact Huc | ].
  split; [ apply env_rel2_empty | split; [ constructor | ] ].
  split; [ apply statics_rel_empty | ].
  split; [ reflexivity | split; [ reflexivity | ] ].
  split; [ exact GK_nil | split; [ exact HIE | exact HFV ] ].
Qed.

(* The relation with the invariants of the first run. *)
Definition uc_rel (s t : state) : Prop :=
  related2 s t ∧ pa_inv s ∧ flow_run s ∧ over_run s ∧ rem_run s.

Lemma uc_rel_answered (s t : state) :
  uc_rel s t -> answered uc_rel eq measure s t.
Proof.
  intros (Hr & Hinv & Hfl0 & Hov0 & Hrm0).
  exact (answered_pa_inv s t Hinv Hfl0 Hov0 Hrm0
           (related2_answered s t Hr Hinv (Hfl0 0 s eq_refl)
              (Hov0 0 s eq_refl) (Hrm0 0 s eq_refl))).
Qed.

(* Each state that the first run comes to, and from which it steps, is
   related to one that the second comes to. *)
Lemma uc_reach (p q : expr) :
  uc M dead CS NR RCH OV REM [] p q -> IE p -> FV p [] ->
  flow_run (State p [] [] empty_static_env empty_heap no_reads) ->
  over_run (State p [] [] empty_static_env empty_heap no_reads) ->
  rem_run (State p [] [] empty_static_env empty_heap no_reads) ->
  ∀ (n : nat) (t : state),
    run n (State p [] [] empty_static_env empty_heap no_reads) = Step t ->
    step t <> Undefined ->
    ∃ (m : nat) (t' : state),
      run m (State q [] [] empty_static_env empty_heap no_reads) = Step t'
      ∧ related2 t t'.
Proof.
  intros Huc HIE HFV Hfl Hov Hrm n t Hrun Ht.
  assert (H0 : uc_rel (State p [] [] empty_static_env empty_heap no_reads)
                 (State q [] [] empty_static_env empty_heap no_reads)).
  { split; [ exact (related_initial p q Huc HIE HFV) | ].
    split; [ apply pa_inv_initial | ].
    split; [ exact Hfl | split; [ exact Hov | exact Hrm ] ]. }
  destruct (FlambdaReaperTypesCallsExitProofs.shrinking_reaches uc_rel eq
              measure uc_rel_answered n _ _ t H0 Hrun Ht)
    as (m & t' & Hm & Hr).
  exists m, t'. split; [ exact Hm | exact (proj1 Hr) ].
Qed.

(* At a state of the first run at an [Apply_cont] to the return
   continuation of the code [id], which returns ([NR]), the second run is
   at an [Apply_cont] to the same continuation whose arguments have values
   related to those of the first at the shapes of the results of the
   code. *)
Lemma return_shapes (s t : state) (ac : apply_cont) (id : code_id)
    (cs : code_shape) (vs : list value) :
  related2 s t -> state_expr s = Apply_cont ac ->
  RK (ac_continuation ac) id -> CS id = Some cs -> NR id = false ->
  eval_simples (state_vars s) (ac_args ac) = Some vs ->
  ∃ (ac' : apply_cont) (vs' : list value),
    state_expr t = Apply_cont ac'
    ∧ ac_continuation ac' = ac_continuation ac
    ∧ eval_simples (state_vars t) (ac_args ac') = Some vs'
    ∧ vrel (cs_results cs) vs vs'.
Proof.
  intros [(K & Huc & Hvars & _ & _ & _ & _ & HGK & _ & HFV)
         | [(ap & ap' & cs0 & Hp & _) | (ac0 & ac' & ksh & Hp & Hq & Hk & _
                                       & Hargs & _ & _ & _ & HGN & _)]]
    Hs Hr Hcs Hnr Hvs.
  - rewrite Hs in Huc, HFV.
    assert (HK : lookup (ac_continuation ac) K <> None).
    { apply (HFV (ac_continuation ac) id); [ left; reflexivity | exact Hr ]. }
    destruct (lookup (ac_continuation ac) K) as [ksh | ] eqn:Hl;
      [ | exfalso; exact (HK eq_refl) ].
    pose proof (HGK _ ksh Hl id cs Hr Hcs) as Hksh.
    unfold ret_entry in Hksh. rewrite Hnr in Hksh. subst ksh.
    destruct t as [q vars' conts' S' hp' rd'].
    cbn [state_expr state_vars] in Huc, Hvars |- *.
    inversion Huc; subst.
    match goal with
    | H : ac_rel2 _ _ _ ac ?a |- _ =>
      destruct H as (Hk & _ & Hargs & _); rename a into ac'
    end.
    unfold kshape_at in Hargs. rewrite Hl in Hargs. cbn [ks_shapes] in Hargs.
    destruct (args_vrel M dead _ _ _ Hargs _ _ vs Hvars Hvs)
      as (vs' & Hvs' & Hv).
    exists ac', vs'.
    split; [ reflexivity | split; [ exact Hk | ] ].
    split; [ exact Hvs' | exact Hv ].
  - rewrite Hs in Hp. discriminate Hp.
  - rewrite Hs in Hp. injection Hp as <-.
    pose proof (HGN id cs Hr Hcs) as Hksh.
    unfold ret_entry in Hksh. rewrite Hnr in Hksh. subst ksh.
    destruct (Hargs vs Hvs) as (vs' & Hvs' & Hv).
    exists ac', vs'.
    split; [ exact Hq | split; [ exact Hk | ] ].
    split; [ exact Hvs' | exact Hv ].
Qed.

(* At a state of the first run at an [Apply_cont] to a continuation of
   [NWR], the states are related by [related_main]. *)
Lemma return_main (s t : state) (ac : apply_cont) :
  related2 s t -> state_expr s = Apply_cont ac -> NWR (ac_continuation ac) ->
  related_main s t.
Proof.
  intros [Hm | [(ap & ap' & cs0 & Hp & _) | (ac0 & ac' & ksh & Hp & _ & _ & _
                                           & _ & _ & _ & _ & _ & Hnw)]]
    Hs Hn; [ exact Hm | | ]; rewrite Hs in Hp; [ discriminate Hp | ].
  injection Hp as <-. exfalso. exact (Hnw Hn).
Qed.

End Shapes.
