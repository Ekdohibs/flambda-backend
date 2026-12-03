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

(* The construction of the relation with carriers
   (FlambdaReaperUnboxingRefinesClosuresHeldSimProofs.rv) by the two
   rebuilds of a unit of the fragment of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v ([rebuild_rv]).

   The names of the relation are those of
   FlambdaReaperUnboxingRefinesClosuresProofs.v ([M']) with the carriers
   added, with no field ([MH]); a name that is no carrier has the same
   fields in both ([MH_agree_var]), and no carrier is a name of [M']
   (the fragment checks that a carrier is neither unboxed nor changed).
   The shapes of the carriers are those that [held] gives, those of the
   parameters of a continuation those that [held_conts] gives
   ([kshapes]), and the continuations some of whose parameters may be
   carriers ([DK]) those of [held_conts].

   The relation without carriers
   (FlambdaReaperUnboxingRefinesClosuresSimProofs.rr) inspects only names
   of its first term: where none of them is a carrier, and no
   continuation of it is one of [DK] or of [E], it relates what [rv]
   relates, with [MH] for [M'] and the continuations [E] added to those
   that are dead ([rr_lift]): the names that it asks to be plain, to have
   fields or not to be the variables of fields have the same answers in
   [M'] and in [MH] (section [Agree]), and the continuations that it
   applies have no carrier among their parameters ([no_carriers_out]).
   The code of the unit and its calls are rebuilt as
   FlambdaReaperUnboxingRefinesClosuresProofs.v has them, into terms
   related by [rr], which [rr_lift] lifts. The first rebuild of a term has
   the variables of the term and names of wrappers from [ff], which no
   carrier is (a carrier is a name of the unit), and the continuations of
   the term and [ff] ([cc_names], [rebuild_apply_cc_names] for a call):
   so the code of the first rebuilt unit holds no carrier and no
   continuation of [DK], as the fragment checks of the code of the unit
   ([held_out_of_code], [reprh_hoc], [hoc_preserved]), and a call of the
   first rebuild holds no carrier, its continuations those of the call,
   which the fragment checks are not of [DK], and [ff].

   The rest of the construction is that of
   FlambdaReaperUnboxingRefinesClosuresProofs.rebuild_rr, the relation
   being [rv]: a [Let] of the fragment of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v, none of whose names is a
   carrier, is rebuilt as [let_rebuilt] has it ([let_rebuilt_v]); the
   [Let]s of carriers ([held_let_rebuilt]) are kept alike by both
   rebuilds: a block of a carrier has its fields rebuilt alike (poison
   where nothing reads them), which fit the shape of the carrier
   ([block_fields_fit]: a field of shape [Some r] is a changed name of
   representation [r] that both keep, a field of shape [None] is plain or
   poison); a load from a carrier, of a plain name or of a changed name,
   reads the carrier, which both keep; and so does an alias of a carrier.
   A handler keeps the same parameters in both rebuilds, of the shapes of
   its continuation ([params_fit_kept]); an [Apply_cont] and the arms of
   a switch give it the arguments that its mask keeps, which fit them
   ([rewritten_args_fit]).

   [rebuild_rv] holds for any rewriting [types] of what the parameters
   kept state, so that the statements with types follow too.

   [rebuild_rv_d] is [rebuild_rv] for the fragment of
   FlambdaReaperUnboxingRefinesClosuresHeldUsesSpec.v, which does not
   check the uses of the carriers aliased or read from, nor that of the
   changed name of a field of shape [Some r]: a [Let] whose name has no
   use is removed by both rebuilds, and where it has one, the edges of the
   [Let] and the rules give the carrier it reads a use
   ([held_let_rebuilt_d]); the changed name of a field used has one where
   the table of the uses of fields is that of the rules
   ([field_used_usage], [block_fields_fit_d]). The rest is the proof of
   [rebuild_rv], copied ([let_rebuilt_v_d], [reprh_hoc_d]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaRenameApartSpec FlambdaKindModel
  FlambdaModel FlambdaPrimitiveModel FlambdaBindersSpec FlambdaWellFormedSpec
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs
  FlambdaSemanticsSpec
  FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild
  FlambdaReaperFlowSpec FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresHeldSimProofs
  FlambdaReaperUnboxingRefinesClosuresCallsSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresHeldSpec
  FlambdaReaperUnboxingRefinesClosuresHeldUsesSpec
  FlambdaReaperUnboxingRefinesClosuresProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaRenameApartProofs FlambdaReaperFlowProofs FlambdaReaperRebuildProofs.
Import ListNotations.

Local Abbreviation args_rel2 :=
  FlambdaReaperUnboxingRefinesCallsSimProofs.args_rel2.
Local Abbreviation params_rel2 :=
  FlambdaReaperUnboxingRefinesCallsSimProofs.params_rel2.
Local Abbreviation plain2 := FlambdaReaperUnboxingRefinesCallsSimProofs.plain2.
Local Abbreviation plain_simple2 :=
  FlambdaReaperUnboxingRefinesCallsSimProofs.plain_simple2.

(* ======================================================================== *)
(* Code with no carrier                                                     *)
(* ======================================================================== *)

Section HeldCode.

Variable held : finite_map shape.
Variable held_conts : finite_map pshapes.

(* No carrier, and no continuation of [held_conts], in the code of a
   term. *)
Fixpoint held_out_of_code (e : expr) : bool :=
  match e with
  | Let _ _ _ body => held_out_of_code body
  | Let_static bindings body =>
    no_held held (flat_map variables_in_binding bindings)
    && forallb (not_held_cont held_conts)
         (flat_map continuations_in_binding bindings)
    && held_out_of_code body
  | Let_cont_non_recursive _ h body =>
    held_out_of_code_h h && held_out_of_code body
  | Let_cont_recursive handlers body =>
    forallb (fun kh => held_out_of_code_h (snd kh)) handlers
    && held_out_of_code body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => true
  end
with held_out_of_code_h (h : continuation_handler) : bool :=
  match h with
  | Handler _ _ handler => held_out_of_code handler
  end.


End HeldCode.

(* ======================================================================== *)
(* Names with the same fields                                               *)
(* ======================================================================== *)

Section Agree.

Variable M1 M2 : list (node * unboxed_fields).
(* The names that have the same fields in [M1] and [M2]. *)
Variable ok : variable -> Prop.
Hypothesis agree_var : ∀ z : variable,
  ok z -> Keyed.lookup node_eqb (Node_variable z) M2
          = Keyed.lookup node_eqb (Node_variable z) M1.
Hypothesis agree_sym : ∀ s : symbol,
  Keyed.lookup node_eqb (Node_symbol s) M2
  = Keyed.lookup node_eqb (Node_symbol s) M1.
Hypothesis agree_fv : field_variables M2 = field_variables M1.
Variable CH : variable -> option closure_repr.

Definition oks (zs : list variable) : Prop := ∀ z : variable, z ∈ zs -> ok z.

Lemma oks_app (l l' : list variable) : oks (l ++ l') -> oks l ∧ oks l'.
Proof.
  intros H. split; intros z Hz; apply H, in_or_app; [ left | right ];
    exact Hz.
Qed.

Lemma oks_incl (l l' : list variable) : incl l l' -> oks l' -> oks l.
Proof. intros Hi H z Hz. exact (H z (Hi z Hz)). Qed.

Lemma fields_of_agree (z : variable) :
  ok z -> fields_of M2 z = fields_of M1 z.
Proof. intros H. unfold fields_of. exact (agree_var z H). Qed.

Lemma plain_variable_agree (z : variable) :
  ok z -> plain_variable M2 z = plain_variable M1 z.
Proof.
  intros H. unfold plain_variable, Keyed.is_bound.
  rewrite (agree_var z H), agree_fv. reflexivity.
Qed.

Lemma plain_simple_agree (s : simple) :
  oks (variables_in_simple s) -> plain_simple M2 s = plain_simple M1 s.
Proof.
  intros H. destruct s as [z | sym | c]; cbn [plain_simple];
    [ | | reflexivity ].
  - apply plain_variable_agree. apply H. left. reflexivity.
  - unfold Keyed.is_bound. rewrite agree_sym. reflexivity.
Qed.

Lemma plain_simples_agree (l : list simple) :
  oks (variables_in_simples l) ->
  forallb (plain_simple M2) l = forallb (plain_simple M1) l.
Proof.
  induction l as [ | s l IH]; intros H; [ reflexivity | ].
  unfold variables_in_simples in H. cbn [flat_map] in H.
  apply oks_app in H as [Hs Hl]. cbn [forallb].
  rewrite (plain_simple_agree s Hs), (IH Hl). reflexivity.
Qed.

Lemma named_plain_agree (d : named) :
  oks (variables_in_named d) ->
  named_plain M2 d = named_plain M1 d.
Proof.
  intros H. destruct d; cbn [named_plain variables_in_named] in *;
    try reflexivity.
  - exact (plain_simple_agree _ H).
  - exact (plain_simples_agree _ H).
Qed.

Lemma alloc_field_vars (d : named) (f : field) (kind : flambda_kind)
    (s : simple) :
  alloc_field d f kind s -> incl (variables_in_simple s) (variables_in_named d).
Proof.
  intros H z Hz. destruct d as [ | p args | | | | | ]; try contradiction.
  cbn [variables_in_named]. unfold variables_in_simples.
  apply in_flat_map. exists s. split; [ | exact Hz ].
  destruct p as [p | p | p | p | p]; try contradiction.
  - destruct p; try contradiction. destruct args as [ | c [ | ]];
      try contradiction.
    destruct H as (_ & _ & ->). left. reflexivity.
  - destruct p as [[tag] | ]; try contradiction.
    destruct H as (i & _ & _ & Hnth). exact (nth_error_In _ _ Hnth).
Qed.

Lemma alloc_entry_agree (x : variable) (d : named)
    (fu : field * unboxed_field) (l : list (variable * flambda_kind * simple)) :
  oks (variables_in_named d) ->
  alloc_entry M1 x d fu l -> alloc_entry M2 x d fu l.
Proof.
  intros Hd. destruct fu as [f [v | nested]]; cbn [alloc_entry].
  - intros (kind & s & -> & Hf & Hs). exists kind, s.
    split; [ reflexivity | split; [ exact Hf | ] ].
    rewrite plain_simple_agree; [ exact Hs | ].
    exact (oks_incl _ _ (alloc_field_vars d f kind s Hf) Hd).
  - intros (b & fb & pairs & Hf & Hb & Hxb & Hp & ->).
    exists b, fb, pairs. split; [ exact Hf | ].
    split; [ | split; [ exact Hxb | split; [ exact Hp | reflexivity ] ] ].
    rewrite fields_of_agree; [ exact Hb | ].
    apply Hd. apply (alloc_field_vars d f Value (Var b) Hf). left.
    reflexivity.
Qed.

Lemma alloc_entries_agree (x : variable) (d : named)
    (fields : unboxed_fields)
    (ls : list (list (variable * flambda_kind * simple))) :
  oks (variables_in_named d) ->
  Forall2 (alloc_entry M1 x d) fields ls ->
  Forall2 (alloc_entry M2 x d) fields ls.
Proof.
  intros Hd. induction 1; constructor; [ | assumption ].
  exact (alloc_entry_agree x d _ _ Hd H).
Qed.

Lemma local_binding_agree (b : static_binding) :
  oks (variables_in_binding b) ->
  local_binding M2 b = local_binding M1 b.
Proof.
  intros H. destruct b as [ | | s [ | | tag fields | | | ]];
    cbn [local_binding]; try reflexivity.
  apply plain_simples_agree. exact H.
Qed.

Lemma lookup_slot_vars (vs : list (value_slot * simple)) (w : value_slot)
    (a : simple) :
  lookup w vs = Some a -> incl (variables_in_simple a) (variables_in_slots vs).
Proof.
  intros H z Hz. apply lookup_in in H. unfold variables_in_slots.
  apply in_flat_map. exists (w, a). split; [ exact H | exact Hz ].
Qed.

Lemma new_slot_agree (vs : list (value_slot * simple))
    (fu : field * unboxed_field) :
  oks (variables_in_slots vs) -> new_slot M2 vs fu = new_slot M1 vs fu.
Proof.
  intros H. destruct fu as [f u]. destruct f; cbn [new_slot]; try reflexivity.
  destruct (lookup _ vs) as [a | ] eqn:Ha; [ | reflexivity ].
  destruct u as [s | nested]; [ reflexivity | ].
  destruct a as [b | | ]; try reflexivity.
  rewrite fields_of_agree; [ reflexivity | ].
  apply H. apply (lookup_slot_vars vs _ _ Ha). left. reflexivity.
Qed.

Lemma new_slots_agree (r : closure_repr) (vs : list (value_slot * simple)) :
  oks (variables_in_slots vs) -> new_slots M2 r vs = new_slots M1 r vs.
Proof.
  intros H. unfold new_slots. apply flat_map_ext. intros fu.
  exact (new_slot_agree vs fu H).
Qed.

Lemma set_field_ok_agree (vs : list (value_slot * simple))
    (fu : field * unboxed_field) :
  oks (variables_in_slots vs) ->
  set_field_ok M1 CH vs fu -> set_field_ok M2 CH vs fu.
Proof.
  intros H. destruct fu as [f u]. destruct f; cbn [set_field_ok]; try easy.
  intros (a & Ha & Hu). exists a. split; [ exact Ha | ].
  destruct u as [s | nested].
  - rewrite plain_simple_agree; [ exact Hu | ].
    exact (oks_incl _ _ (lookup_slot_vars vs _ _ Ha) H).
  - destruct Hu as (b & fb & pairs & -> & Hb & Hfb & Hp).
    exists b, fb, pairs. split; [ reflexivity | split; [ exact Hb | ] ].
    rewrite fields_of_agree; [ split; [ exact Hfb | exact Hp ] | ].
    apply H. apply (lookup_slot_vars vs _ _ Ha). left. reflexivity.
Qed.

Lemma plain2_agree (z : variable) :
  ok z -> plain2 M2 [] z = plain2 M1 [] z.
Proof.
  intros H. unfold FlambdaReaperUnboxingRefinesCallsSimProofs.plain2.
  rewrite (plain_variable_agree z H). reflexivity.
Qed.

Lemma plain_simple2_agree (s : simple) :
  oks (variables_in_simple s) -> plain_simple2 M2 [] s = plain_simple2 M1 [] s.
Proof.
  intros H. destruct s as [z | sym | c];
    cbn [FlambdaReaperUnboxingRefinesCallsSimProofs.plain_simple2];
    [ | | reflexivity ].
  - apply plain2_agree. apply H. left. reflexivity.
  - unfold Keyed.is_bound. rewrite agree_sym. reflexivity.
Qed.

Lemma plain_simples2_agree (l : list simple) :
  oks (variables_in_simples l) ->
  forallb (plain_simple2 M2 []) l = forallb (plain_simple2 M1 []) l.
Proof.
  induction l as [ | s l IH]; intros H; [ reflexivity | ].
  unfold variables_in_simples in H. cbn [flat_map] in H.
  apply oks_app in H as [Hs Hl]. cbn [forallb].
  rewrite (plain_simple2_agree s Hs), (IH Hl). reflexivity.
Qed.

Lemma args_rel2_agree
    (sh : list FlambdaReaperUnboxingRefinesCallsSimProofs.pshape)
    (args args' : list simple) :
  args_rel2 M1 [] sh args args' -> oks (variables_in_simples args) ->
  args_rel2 M2 [] sh args args'.
Proof.
  induction 1; intros Hz; unfold variables_in_simples in Hz;
    cbn [flat_map] in Hz.
  - constructor. rewrite plain_simples2_agree; assumption.
  - constructor.
  - apply oks_app in Hz as [Ha Hz]. constructor; [ | exact (IHargs_rel2 Hz) ].
    rewrite plain_simple2_agree; assumption.
  - apply oks_app in Hz as [Ha Hz]. constructor; [ | exact (IHargs_rel2 Hz) ].
    destruct H as [H | (-> & H)]; [ left; exact H | right ].
    split; [ reflexivity | ]. rewrite plain_simple2_agree; assumption.
  - apply oks_app in Hz as [Hy Hz].
    apply (FlambdaReaperUnboxingRefinesCallsSimProofs.args_rel2_unboxed
             M2 [] sh fields fields_y y pairs args args');
      [ | exact H0 | exact (IHargs_rel2 Hz) ].
    rewrite fields_of_agree; [ exact H | apply Hy; left; reflexivity ].
Qed.

Lemma params_rel2_agree
    (sh : list FlambdaReaperUnboxingRefinesCallsSimProofs.pshape)
    (pk pk' : list (variable * flambda_kind)) :
  params_rel2 M1 [] sh pk pk' -> oks (map fst pk) ->
  params_rel2 M2 [] sh pk pk'.
Proof.
  induction 1; intros Hz; cbn [map fst] in Hz.
  - constructor.
  - apply FlambdaReaperUnboxingRefinesCallsSimProofs.params_rel2_plain;
      [ rewrite plain2_agree; [ assumption | apply Hz; left; reflexivity ]
      | apply IHparams_rel2; intros z H'; apply Hz; right; exact H' ].
  - apply FlambdaReaperUnboxingRefinesCallsSimProofs.params_rel2_dead;
      [ assumption
      | rewrite fields_of_agree; [ assumption | apply Hz; left; reflexivity ]
      | rewrite agree_fv; assumption
      | apply IHparams_rel2; intros z H'; apply Hz; right; exact H' ].
  - apply FlambdaReaperUnboxingRefinesCallsSimProofs.params_rel2_unboxed;
      [ rewrite fields_of_agree; [ eassumption | apply Hz; left; reflexivity ]
      | rewrite agree_fv; assumption
      | apply IHparams_rel2; intros z H'; apply Hz; right; exact H' ].
Qed.

Lemma callee_ok_agree (ci : code_info) (s : simple) :
  oks (variables_in_simple s) -> callee_ok M1 CH ci s -> callee_ok M2 CH ci s.
Proof.
  intros Hz. unfold callee_ok. destruct (ci_my_closure ci); [ easy | ].
  rewrite plain_simple_agree; [ easy | exact Hz ].
Qed.

Lemma my_closure_ok_agree (ci : code_info) (z : variable) :
  ok z -> my_closure_ok M1 CH ci z -> my_closure_ok M2 CH ci z.
Proof.
  intros Hz. unfold my_closure_ok. destruct (ci_my_closure ci); [ easy | ].
  rewrite plain_variable_agree; [ easy | exact Hz ].
Qed.

Lemma plain_variables_agree (l : list variable) :
  oks l -> forallb (plain_variable M2) l = forallb (plain_variable M1) l.
Proof.
  induction l as [ | z l IH]; intros H; [ reflexivity | ].
  cbn [forallb]. rewrite (plain_variable_agree z (H z (or_introl eq_refl))).
  rewrite IH; [ reflexivity | intros z' H'; apply H; right; exact H' ].
Qed.

Lemma params_frame_agree (ci : code_info) (c c' : code) :
  oks (code_params c) -> params_frame M1 CH ci c c' ->
  params_frame M2 CH ci c c'.
Proof.
  intros Hz. unfold params_frame.
  destruct (plain_shapes (ci_params ci)).
  - intros (H1 & H2 & H3 & H4). split; [ exact H1 | split; [ exact H2 | ] ].
    rewrite plain_variables_agree;
      [ split; [ exact H3 | exact H4 ] | exact Hz ].
  - intros (H1 & H2 & (sh & pk & pk' & Hp & Hp' & Hrel & Hfits) & H4).
    split; [ exact H1 | split; [ exact H2 | ] ]. split; [ | exact H4 ].
    exists sh, pk, pk'. split; [ exact Hp | split; [ exact Hp' | ] ].
    split; [ | exact Hfits ]. apply (params_rel2_agree sh pk pk' Hrel).
    rewrite <- Hp. exact Hz.
Qed.

Lemma code_frame_agree (CS : code_id -> option code_info) (id : code_id)
    (c c' : code) (ci : code_info) :
  oks (code_my_closure c :: code_params c) ->
  code_frame M1 CH CS id c c' ci -> code_frame M2 CH CS id c c' ci.
Proof.
  intros Hz (H1 & H2 & H3 & H4 & H5 & H6 & H7 & H8 & H9 & H10).
  split; [ exact H1 | ].
  split; [ apply params_frame_agree; [ | exact H2 ] | ].
  { intros z H. apply Hz. right. exact H. }
  do 7 (split; [ assumption | ]).
  apply my_closure_ok_agree; [ apply Hz; left; reflexivity | exact H10 ].
Qed.

Lemma args_frame_agree (ci : code_info) (ap : apply_expr)
    (args' : list simple) (aa' : arity) :
  oks (variables_in_simples (ap_args ap)) ->
  args_frame M1 ci ap args' aa' -> args_frame M2 ci ap args' aa'.
Proof.
  intros Hz. unfold args_frame. destruct (plain_shapes (ci_params ci)).
  - intros (H1 & H2 & H3). split; [ exact H1 | split; [ exact H2 | ] ].
    rewrite plain_simples_agree; [ exact H3 | exact Hz ].
  - intros (H1 & H2 & H3). split; [ | split; [ exact H2 | exact H3 ] ].
    exact (args_rel2_agree _ _ _ H1 Hz).
Qed.

Lemma apply_vars (ap : apply_expr) :
  oks (variables_in_apply ap) ->
  oks (variables_in_simple (ap_callee ap))
  ∧ oks (variables_in_simples (ap_args ap))
  ∧ oks (variables_in_simples (exn_extra_simples ap)).
Proof.
  unfold variables_in_apply. intros H. apply oks_app in H as [H1 H].
  apply oks_app in H as [H2 H3]. split; [ exact H1 | split; assumption ].
Qed.

Lemma call_ok_c_agree (CS : code_id -> option code_info) (ap : apply_expr)
    (id : code_id) (ci : code_info) :
  oks (variables_in_apply ap) ->
  call_ok_c M1 CH CS ap id ci -> call_ok_c M2 CH CS ap id ci.
Proof.
  intros Hz. destruct (apply_vars ap Hz) as (Hc & Ha & He).
  intros (H1 & H2 & H3 & H4 & H5 & H6 & H7).
  split; [ exact H1 | split; [ exact H2 | ] ].
  split; [ exact (callee_ok_agree ci _ Hc H3) | ].
  rewrite plain_simples_agree; [ split; [ exact H4 | ] | exact Ha ].
  rewrite plain_simples_agree; [ split; [ exact H5 | ] | exact He ].
  split; assumption.
Qed.

Lemma call_ok_u_agree (CS : code_id -> option code_info) (ap : apply_expr)
    (id : code_id) (ci : code_info) (args' : list simple) (aa' : arity) :
  oks (variables_in_apply ap) ->
  call_ok_u M1 CH CS ap id ci args' aa' ->
  call_ok_u M2 CH CS ap id ci args' aa'.
Proof.
  intros Hz. destruct (apply_vars ap Hz) as (Hc & Ha & He).
  intros (H1 & H2 & H3 & H4 & H5 & H6).
  split; [ exact H1 | split; [ exact H2 | ] ].
  split; [ exact (callee_ok_agree ci _ Hc H3) | ].
  split; [ exact (args_frame_agree ci ap args' aa' Ha H4) | ].
  rewrite plain_simples_agree; [ split; [ exact H5 | exact H6 ] | exact He ].
Qed.

Lemma never_ok_agree (CS : code_id -> option code_info)
    (RCH : bool -> variable -> code_id -> Prop) (ap : apply_expr) :
  oks (variables_in_apply ap) ->
  never_ok M1 CH CS RCH ap -> never_ok M2 CH CS RCH ap.
Proof.
  intros Hz. destruct (apply_vars ap Hz) as (Hc & Ha & He).
  intros [(id & ci & Hok & Hn) | (f & Hf & H1 & H2 & H3 & H4)].
  - left. exists id, ci. split; [ exact (call_ok_c_agree CS ap id ci Hz Hok)
                                | exact Hn ].
  - right. exists f. split; [ exact Hf | ].
    rewrite plain_variable_agree;
      [ | apply Hc; rewrite Hf; left; reflexivity ].
    rewrite plain_simples_agree; [ | exact Ha ].
    rewrite plain_simples_agree; [ | exact He ].
    split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | exact H4 ] ] ].
Qed.

End Agree.

(* ======================================================================== *)
(* The names with the carriers                                              *)
(* ======================================================================== *)


(* The carriers, with no field. *)
Definition held_fields (held : finite_map shape)
    : list (node * unboxed_fields) :=
  map (fun '(x, _) => (Node_variable x, [])) held.

(* The names of the relation with the carriers. *)
Definition MH (M : list (node * unboxed_fields)) (held : finite_map shape)
    : list (node * unboxed_fields) :=
  held_fields held ++ M.

Lemma node_eqb_vars (z x : variable) :
  node_eqb (Node_variable z) (Node_variable x) = Pos.eqb z x.
Proof.
  unfold node_eqb. destruct (node_eq_dec _ _) as [H | H];
    destruct (Pos.eqb_spec z x); congruence.
Qed.

Lemma node_eqb_sym_var (s : symbol) (x : variable) :
  node_eqb (Node_symbol s) (Node_variable x) = false.
Proof. unfold node_eqb. destruct (node_eq_dec _ _); congruence. Qed.

Lemma lookup_held_fields (held : finite_map shape) (z : variable) :
  Keyed.lookup node_eqb (Node_variable z) (held_fields held)
  = option_map (fun _ => []) (lookup z held).
Proof.
  induction held as [ | [x shs] l IH]; [ reflexivity | ].
  cbn [held_fields map]. rewrite keyed_lookup_cons, lookup_cons, node_eqb_vars.
  destruct (Pos.eqb z x); [ reflexivity | exact IH ].
Qed.

Lemma lookup_held_fields_sym (held : finite_map shape) (s : symbol) :
  Keyed.lookup node_eqb (Node_symbol s) (held_fields held) = None.
Proof.
  induction held as [ | [x shs] l IH]; [ reflexivity | ].
  cbn [held_fields map]. rewrite keyed_lookup_cons, node_eqb_sym_var.
  exact IH.
Qed.

Lemma field_variables_MH (M : list (node * unboxed_fields))
    (held : finite_map shape) :
  field_variables (MH M held) = field_variables M.
Proof.
  unfold MH, field_variables. rewrite flat_map_app.
  replace (flat_map (fun '(_, fields) => map fst (fields_leaves fields))
             (held_fields held))
    with (@nil variable); [ reflexivity | ].
  induction held as [ | [x shs] l IH]; [ reflexivity | exact IH ].
Qed.

Lemma MH_agree_var (M : list (node * unboxed_fields))
    (held : finite_map shape) (z : variable) :
  lookup z held = None ->
  Keyed.lookup node_eqb (Node_variable z) (MH M held)
  = Keyed.lookup node_eqb (Node_variable z) M.
Proof.
  intros H. unfold MH. rewrite keyed_lookup_app, lookup_held_fields, H.
  reflexivity.
Qed.

Lemma MH_agree_sym (M : list (node * unboxed_fields))
    (held : finite_map shape) (s : symbol) :
  Keyed.lookup node_eqb (Node_symbol s) (MH M held)
  = Keyed.lookup node_eqb (Node_symbol s) M.
Proof.
  unfold MH. rewrite keyed_lookup_app, lookup_held_fields_sym. reflexivity.
Qed.

Lemma fields_of_MH_held (M : list (node * unboxed_fields))
    (held : finite_map shape) (x : variable) (shs : shape) :
  lookup x held = Some shs -> fields_of (MH M held) x = Some [].
Proof.
  intros H. unfold fields_of, MH. rewrite keyed_lookup_app, lookup_held_fields,
    H. reflexivity.
Qed.

Lemma kshapes_out (held_conts : finite_map pshapes) (k : continuation) :
  k ∉ map fst held_conts -> kshapes held_conts k = [].
Proof.
  unfold kshapes. intros Hk.
  destruct (lookup k held_conts) as [os | ] eqn:E; [ | reflexivity ].
  exfalso. apply Hk. apply lookup_in in E.
  apply in_map_iff. exists (k, os). split; [ reflexivity | exact E ].
Qed.

Lemma without_app_out (l D E : list continuation) :
  (∀ k : continuation, k ∈ l -> k ∉ E) ->
  without l (D ++ E) = without l D ++ E.
Proof.
  intros H. unfold without. rewrite filter_app. f_equal.
  induction E as [ | k E IH]; [ reflexivity | ].
  cbn [filter].
  destruct (among k l) eqn:Hk; cbn [negb].
  - exfalso. apply among_In in Hk. exact (H k Hk (or_introl eq_refl)).
  - f_equal. apply IH. intros k' Hk' HE. exact (H k' Hk' (or_intror HE)).
Qed.

(* ======================================================================== *)
(* The relation without carriers, lifted                                    *)
(* ======================================================================== *)

Section Lift.

Variable M : list (node * unboxed_fields).
Variable CH : variable -> option closure_repr.
Variable CS : code_id -> option code_info.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable W : variable -> Prop.
Variable REM : code_id -> Prop.
Variable held : finite_map shape.
Variable held_conts : finite_map pshapes.
(* The carriers are not names of [M]. *)
Hypothesis held_M : ∀ (x : variable) (shs : shape),
  lookup x held = Some shs -> fields_of M x = None.

Local Abbreviation CV := (fun x : variable => lookup x held).
Local Abbreviation KS := (kshapes held_conts).
Local Abbreviation DK := (map fst held_conts).
Local Abbreviation M2 := (MH M held).
Local Abbreviation ok := (fun z : variable => lookup z held = None).
Local Abbreviation oks := (oks ok).
Local Abbreviation agv := (MH_agree_var M held).
Local Abbreviation ags := (MH_agree_sym M held).
Local Abbreviation agf := (field_variables_MH M held).

Lemma plain_variable_MH (z : variable) :
  ok z -> plain_variable M2 z = plain_variable M z.
Proof. exact (plain_variable_agree M M2 ok agv agf z). Qed.

Lemma plain_simples_MH (l : list simple) :
  oks (variables_in_simples l) ->
  forallb (plain_simple M2) l = forallb (plain_simple M) l.
Proof. exact (plain_simples_agree M M2 ok agv ags agf l). Qed.

Lemma plain_simple_MH (s : simple) :
  oks (variables_in_simple s) -> plain_simple M2 s = plain_simple M s.
Proof. exact (plain_simple_agree M M2 ok agv ags agf s). Qed.

Lemma fields_of_MH (z : variable) : ok z -> fields_of M2 z = fields_of M z.
Proof. exact (fields_of_agree M M2 ok agv z). Qed.

Lemma ok_of_fields (y : variable) (fs : unboxed_fields) :
  fields_of M y = Some fs -> ok y.
Proof.
  intros H. cbv beta. destruct (lookup y held) as [shs | ] eqn:E;
    [ | reflexivity ].
  rewrite (held_M y shs E) in H. discriminate H.
Qed.

Lemma no_carriers_out (k : continuation) : k ∉ DK -> no_carriers (KS k).
Proof.
  intros Hk. rewrite (kshapes_out held_conts k Hk). exact no_carriers_nil.
Qed.

Lemma args_fit_out (k : continuation) (args : list simple) :
  k ∉ DK -> oks (variables_in_simples args) ->
  forallb (plain_simple M) args = true -> args_fit M2 CV (KS k) args.
Proof.
  intros Hk Hz H n s Hs. rewrite (kshapes_out held_conts k Hk).
  assert (Hp : plain_simple M2 s = true).
  { rewrite plain_simple_MH.
    - rewrite forallb_forall in H. exact (H s (nth_error_In _ _ Hs)).
    - intros z Hz'. apply Hz. unfold variables_in_simples. apply in_flat_map.
      exists s. split; [ exact (nth_error_In _ _ Hs) | exact Hz' ]. }
  destruct n; exact Hp.
Qed.

Lemma params_fit_out (k : continuation) (ps : list variable) :
  k ∉ DK -> oks ps ->
  forallb (plain_variable M) ps = true -> params_fit M2 CV (KS k) ps.
Proof.
  intros Hk Hz H n p Hp. rewrite (kshapes_out held_conts k Hk).
  assert (Hq : plain_variable M2 p = true).
  { rewrite plain_variable_MH; [ | exact (Hz p (nth_error_In _ _ Hp)) ].
    rewrite forallb_forall in H. exact (H p (nth_error_In _ _ Hp)). }
  destruct n; exact Hq.
Qed.

Lemma read_of_vars (d : named) (f : field) (s : simple) :
  read_of d = Some (f, s) ->
  incl (variables_in_simple s) (variables_in_named d).
Proof.
  intros H z Hz.
  destruct d as [ | p args | | | | | ]; try discriminate H.
  destruct p as [p | | | | ]; try discriminate H.
  destruct p; try discriminate H; destruct args as [ | a [ | ]];
    try discriminate H; cbn in H; injection H as _ <-;
    cbn [variables_in_named variables_in_simples flat_map];
    rewrite app_nil_r; exact Hz.
Qed.

Lemma vars_apply_with_continuation (ap : apply_expr) (k : continuation) :
  variables_in_apply (with_continuation ap k) = variables_in_apply ap.
Proof. reflexivity. Qed.

Lemma new_slots_MH (r : closure_repr) (vs : list (value_slot * simple)) :
  oks (variables_in_slots vs) -> new_slots M2 r vs = new_slots M r vs.
Proof.
  intros H. eapply (new_slots_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H ].
Qed.

Lemma set_fields_MH (r : closure_repr) (vs : list (value_slot * simple)) :
  oks (variables_in_slots vs) ->
  Forall (set_field_ok M CH vs) (cr_fields r) ->
  Forall (set_field_ok M2 CH vs) (cr_fields r).
Proof.
  intros H. apply Forall_impl. intros fu Hfu.
  eapply (set_field_ok_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hfu ].
Qed.

Lemma named_plain_MH (d : named) :
  oks (variables_in_named d) -> named_plain M2 d = named_plain M d.
Proof.
  intros H. eapply (named_plain_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H ].
Qed.

Lemma alloc_entries_MH (x : variable) (d : named) (fields : unboxed_fields)
    (ls : list (list (variable * flambda_kind * simple))) :
  oks (variables_in_named d) ->
  Forall2 (alloc_entry M x d) fields ls ->
  Forall2 (alloc_entry M2 x d) fields ls.
Proof.
  intros H Hl. eapply (alloc_entries_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hl ].
Qed.

Lemma local_binding_MH (b : static_binding) :
  oks (variables_in_binding b) -> local_binding M2 b = local_binding M b.
Proof.
  intros H. eapply (local_binding_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H ].
Qed.

Lemma code_frame_MH (id : code_id) (c c' : code) (ci : code_info) :
  oks (code_my_closure c :: code_params c) ->
  code_frame M CH CS id c c' ci -> code_frame M2 CH CS id c c' ci.
Proof.
  intros H Hf. eapply (code_frame_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hf ].
Qed.

Lemma call_ok_u_MH (ap : apply_expr) (id : code_id) (ci : code_info)
    (args' : list simple) (aa' : arity) :
  oks (variables_in_apply ap) ->
  call_ok_u M CH CS ap id ci args' aa' -> call_ok_u M2 CH CS ap id ci args' aa'.
Proof.
  intros H Hc. eapply (call_ok_u_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hc ].
Qed.

Lemma never_ok_MH (ap : apply_expr) :
  oks (variables_in_apply ap) ->
  never_ok M CH CS RCH ap -> never_ok M2 CH CS RCH ap.
Proof.
  intros H Hc. eapply (never_ok_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hc ].
Qed.

Lemma callee_ok_MH (ci : code_info) (s : simple) :
  oks (variables_in_simple s) -> callee_ok M CH ci s -> callee_ok M2 CH ci s.
Proof.
  intros H Hc. eapply (callee_ok_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hc ].
Qed.

Lemma args_frame_MH (ci : code_info) (ap : apply_expr) (args' : list simple)
    (aa' : arity) :
  oks (variables_in_simples (ap_args ap)) ->
  args_frame M ci ap args' aa' -> args_frame M2 ci ap args' aa'.
Proof.
  intros H Hc. eapply (args_frame_agree M M2 ok);
    first [ exact agv | exact ags | exact agf | exact H | exact Hc ].
Qed.

Ltac in_tac :=
  first
    [ assumption
    | (left; reflexivity)
    | (apply in_or_app; left; in_tac)
    | (apply in_or_app; right; in_tac)
    | (right; in_tac) ].

Ltac sub_tac H :=
  let z := fresh "z" in let Hin := fresh "Hin" in
  intros z Hin; apply H; in_tac.

(* The relation without carriers relates what the relation with carriers
   relates, where no name of the first term is a carrier and no
   continuation of it is one of [DK] or of [E], the continuations [E]
   being added to those that are dead. *)
Lemma rr_lift :
  (∀ (D : list continuation) (p q : expr),
     rr M CH CS RCH W REM D p q ->
     ∀ E : list continuation,
       oks (variables_of p) ->
       (∀ k : continuation, k ∈ continuations_of p -> k ∉ DK ∧ k ∉ E) ->
       rv M2 CH CS RCH W REM CV KS DK (D ++ E) p q)
  ∧ (∀ (D : list continuation)
       (hs hs' : list (continuation * continuation_handler)),
       rr_handlers M CH CS RCH W REM D hs hs' ->
       ∀ E : list continuation,
         oks (flat_map (fun kh => variables_in_handler (snd kh)) hs) ->
         (∀ k : continuation,
            k ∈ flat_map (fun kh => fst kh :: continuations_in_handler (snd kh))
                  hs ->
            k ∉ DK ∧ k ∉ E) ->
         rv_handlers M2 CH CS RCH W REM CV KS DK (D ++ E) hs hs')
  ∧ (∀ bs bs' : list static_binding,
       rr_bindings M CH CS RCH W REM bs bs' ->
       oks (flat_map variables_in_binding bs) ->
       (∀ k : continuation, k ∈ flat_map continuations_in_binding bs -> k ∉ DK)
       -> rv_bindings M2 CH CS RCH W REM CV KS DK bs bs').
Proof.
  apply (rr_comb M CH CS RCH W REM
    (fun D p q _ =>
       ∀ E : list continuation,
         oks (variables_of p) ->
         (∀ k : continuation, k ∈ continuations_of p -> k ∉ DK ∧ k ∉ E) ->
         rv M2 CH CS RCH W REM CV KS DK (D ++ E) p q)
    (fun D hs hs' _ =>
       ∀ E : list continuation,
         oks (flat_map (fun kh => variables_in_handler (snd kh)) hs) ->
         (∀ k : continuation,
            k ∈ flat_map (fun kh => fst kh :: continuations_in_handler (snd kh))
                  hs ->
            k ∉ DK ∧ k ∉ E) ->
         rv_handlers M2 CH CS RCH W REM CV KS DK (D ++ E) hs hs')
    (fun bs bs' _ =>
       oks (flat_map variables_in_binding bs) ->
       (∀ k : continuation, k ∈ flat_map continuations_in_binding bs -> k ∉ DK)
       -> rv_bindings M2 CH CS RCH W REM CV KS DK bs bs')).
  - (* rr_let *)
    intros D x kind d body body' Hx Hd Hq Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    apply rv_let.
    + rewrite plain_variable_MH; [ exact Hx | apply Hz; left; reflexivity ].
    + rewrite named_plain_MH; [ exact Hd | sub_tac Hz ].
    + exact Hq.
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_plain_set *)
    intros D x kind slot decls vs body body' Hx Hvs Hr IH E Hz Hk.
    cbn [variables_of continuations_of variables_in_named] in Hz, Hk.
    apply rv_plain_set.
    + rewrite plain_variable_MH; [ exact Hx | apply Hz; left; reflexivity ].
    + rewrite forallb_forall in Hvs |- *. intros ws Hws.
      rewrite plain_simple_MH; [ exact (Hvs ws Hws) | ].
      intros z Hin. apply Hz. right. apply in_or_app. left.
      unfold variables_in_slots. apply in_flat_map. exists ws.
      split; assumption.
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_alloc *)
    intros D x d fields ls body body' Hf Hch Hfv Hent Hq Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    assert (Hx : ok x) by (apply Hz; left; reflexivity).
    apply rv_alloc with (fields := fields); try assumption.
    + rewrite fields_of_MH; assumption.
    + rewrite agf. exact Hfv.
    + apply alloc_entries_MH; [ sub_tac Hz | exact Hent ].
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_alias *)
    intros D x y fields fields_y pairs body body' Hf Hch Hfv Hy Hne Hp Hr IH
      E Hz Hk.
    cbn [variables_of continuations_of variables_in_named
         variables_in_simple] in Hz, Hk.
    assert (Hx : ok x) by (apply Hz; left; reflexivity).
    apply rv_alias with (fields := fields) (fields_y := fields_y);
      try assumption.
    + rewrite fields_of_MH; assumption.
    + rewrite agf. exact Hfv.
    + rewrite fields_of_MH; [ exact Hy | apply Hz; right; left; reflexivity ].
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_load *)
    intros D x d f s y fields fields_y nested pairs body body' Hf Hch Hfv
      Hread Hs Hy Hne Hin Hp Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    assert (Hx : ok x) by (apply Hz; left; reflexivity).
    apply rv_load with (f := f) (s := s) (y := y) (fields := fields)
                       (fields_y := fields_y) (nested := nested);
      try assumption.
    + rewrite fields_of_MH; assumption.
    + rewrite agf. exact Hfv.
    + rewrite fields_of_MH; [ exact Hy | exact (ok_of_fields y _ Hy) ].
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_read *)
    intros D x kind d f s y v fields body body' Hx Hread Hs Hy Hin Hr IH E Hz
      Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    apply rv_read with (f := f) (s := s) (y := y) (fields := fields);
      try assumption.
    + rewrite plain_variable_MH; [ exact Hx | apply Hz; left; reflexivity ].
    + rewrite fields_of_MH; [ exact Hy | exact (ok_of_fields y _ Hy) ].
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_set *)
    intros D x r decls vs body body' Hch Hlk Hfo Hnd Hr IH E Hz Hk.
    cbn [variables_of continuations_of variables_in_named] in Hz, Hk.
    assert (Hvs : oks (variables_in_slots vs)) by sub_tac Hz.
    rewrite <- (new_slots_MH r vs Hvs).
    apply rv_set; try assumption.
    + exact (set_fields_MH r vs Hvs Hfo).
    + rewrite (new_slots_MH r vs Hvs). exact Hnd.
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_proj *)
    intros D x kind d w s y r sl body body' Hx Hsr Hs Hy Hin Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    apply rv_proj with (w := w) (s := s); try assumption.
    + rewrite plain_variable_MH; [ exact Hx | apply Hz; left; reflexivity ].
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_proj_unboxed *)
    intros D x d w s y r fields nested pairs body body' Hf Hch Hfv Hsr Hs Hy
      Hin Hp Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    assert (Hx : ok x) by (apply Hz; left; reflexivity).
    apply rv_proj_unboxed with (w := w) (s := s) (fields := fields)
      (nested := nested); try assumption.
    + rewrite fields_of_MH; assumption.
    + rewrite agf. exact Hfv.
    + apply IH; [ sub_tac Hz | exact Hk ].
  - (* rr_static *)
    intros D bs bs' body body' Hbs IHbs Hr IH E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    apply rv_static.
    + apply IHbs; [ sub_tac Hz | ].
      intros k Hin. apply (Hk k). apply in_or_app. left. exact Hin.
    + apply IH; [ sub_tac Hz | ].
      intros k Hin. apply (Hk k). apply in_or_app. right. exact Hin.
  - (* rr_let_cont *)
    intros D k ps md h h' body body' Hps Hh IHh Hb IHb E Hz Hk.
    cbn [variables_of continuations_of variables_in_handler
         continuations_in_handler] in Hz, Hk.
    assert (Hk0 : k ∉ DK ∧ k ∉ E) by (apply Hk; left; reflexivity).
    apply rv_let_cont.
    + apply params_fit_out; [ exact (proj1 Hk0) | sub_tac Hz | exact Hps ].
    + apply IHh; [ sub_tac Hz | ].
      intros k' Hin. apply Hk. right. apply in_or_app. left. exact Hin.
    + rewrite without_app_out;
        [ | intros k' [<- | []]; exact (proj2 Hk0) ].
      apply IHb; [ sub_tac Hz | ].
      intros k' Hin. apply Hk. right. apply in_or_app. right. exact Hin.
  - (* rr_let_cont_rec *)
    intros D hs hs' body body' Hhs IHhs Hb IHb E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    assert (Hout : ∀ k, k ∈ map fst hs -> k ∉ E).
    { intros k Hin. apply (Hk k). apply in_or_app. left.
      apply in_map_iff in Hin as ([k0 h0] & <- & Hin).
      apply in_flat_map. exists (k0, h0). split; [ exact Hin | left;
                                                  reflexivity ]. }
    apply rv_let_cont_rec; rewrite without_app_out by exact Hout.
    + apply IHhs; [ sub_tac Hz | ].
      intros k Hin. apply Hk. apply in_or_app. left. exact Hin.
    + apply IHb; [ sub_tac Hz | ].
      intros k Hin. apply Hk. apply in_or_app. right. exact Hin.
  - (* rr_apply_cont *)
    intros D ac Hargs HD E Hz Hk.
    cbn [variables_of continuations_of variables_in_apply_cont] in Hz, Hk.
    assert (Hk0 : ac_continuation ac ∉ DK ∧ ac_continuation ac ∉ E)
      by (apply Hk; unfold apply_cont_continuations; left; reflexivity).
    apply rv_apply_cont.
    + apply args_fit_out; [ exact (proj1 Hk0) | exact Hz | exact Hargs ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (HD Hin) | exact (proj2 Hk0 Hin) ].
  - (* rr_switch *)
    intros D scrutinee arms Hs Harms HD E Hz Hk.
    cbn [variables_of continuations_of] in Hz, Hk.
    assert (Harm : ∀ arm, arm ∈ arms ->
              ac_continuation (snd arm) ∉ DK ∧ ac_continuation (snd arm) ∉ E).
    { intros arm Hin. apply Hk. apply in_flat_map. exists arm.
      split; [ exact Hin | unfold apply_cont_continuations; left;
                           reflexivity ]. }
    apply rv_switch.
    + rewrite plain_simple_MH; [ exact Hs | sub_tac Hz ].
    + intros arm Hin. apply args_fit_out; [ exact (proj1 (Harm arm Hin)) | | ].
      * intros z Hz'. apply Hz. apply in_or_app. right. apply in_flat_map.
        exists arm. split; [ exact Hin | exact Hz' ].
      * rewrite forallb_forall in Harms. exact (Harms arm Hin).
    + intros arm Hin Hin'. apply in_app_or in Hin' as [Hin' | Hin'];
        [ exact (HD arm Hin Hin') | exact (proj2 (Harm arm Hin) Hin') ].
  - (* rr_invalid *)
    intros D E _ _. apply rv_invalid.
  - (* rr_call *)
    intros D ap id ci args' aa' Hkind Hcs Hcallee Hargs Hextra Hlen Hk Hx E Hz
      HK.
    cbn [variables_of continuations_of continuations_in_apply] in Hz, HK.
    destruct (apply_vars ok ap Hz) as (Hc & Ha & He).
    assert (H1 := HK _ (or_introl eq_refl)).
    assert (H2 := HK _ (or_intror (or_introl eq_refl))).
    apply rv_call with (id := id) (ci := ci); try assumption.
    + exact (callee_ok_MH ci _ Hc Hcallee).
    + exact (args_frame_MH ci ap args' aa' Ha Hargs).
    + rewrite plain_simples_MH; assumption.
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hk Hin) | exact (proj2 H1 Hin) ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H1)).
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_call_ind *)
    intros D ap f Hf Hpf Hind Hargs Hextra Hk Hx E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply] in Hz, HK.
    destruct (apply_vars ok ap Hz) as (Hc & Ha & He).
    assert (H1 := HK _ (or_introl eq_refl)).
    assert (H2 := HK _ (or_intror (or_introl eq_refl))).
    apply rv_call_ind with (f := f); try assumption.
    + rewrite plain_variable_MH; [ exact Hpf | ].
      apply Hc. rewrite Hf. left. reflexivity.
    + rewrite plain_simples_MH; assumption.
    + rewrite plain_simples_MH; assumption.
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hk Hin) | exact (proj2 H1 Hin) ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H1)).
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_call_never *)
    intros D ap k Hn Hk Hx E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply] in Hz, HK.
    assert (H2 := HK _ (or_intror (or_introl eq_refl))).
    apply rv_call_never.
    + exact (never_ok_MH ap Hz Hn).
    + apply in_or_app. left. exact Hk.
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_call_never_r *)
    intros D ap w wps wmd Hn Hw Hx E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply] in Hz, HK.
    assert (H2 := HK _ (or_intror (or_introl eq_refl))).
    apply rv_call_never_r; try assumption.
    + exact (never_ok_MH ap Hz Hn).
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_call_never_wraps *)
    intros D ap wc cps cmd hb w wps wmd Hn Hwc Hw Hx E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply
         variables_in_handler continuations_in_handler] in Hz, HK.
    assert (H2 : ap_exn_continuation ap ∉ DK
                 ∧ ap_exn_continuation ap ∉ E) by (apply HK; in_tac).
    apply rv_call_never_wraps; try assumption.
    + apply never_ok_MH; [ sub_tac Hz | exact Hn ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_let_cont_never *)
    intros D k h body body' Hk Hr IH E Hz HK.
    cbn [variables_of continuations_of] in Hz, HK.
    apply rv_let_cont_never; [ exact Hk | ].
    apply (IH E); [ sub_tac Hz | ].
    intros k' Hin. apply HK. right. apply in_or_app. right. exact Hin.
  - (* rr_call_wraps *)
    intros D ap id ci args' aa' k wc cps cmd cargs w wps wmd wargs Hok Hwc Hw
      Hk Hx HW Hwrap E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply
         variables_in_handler continuations_in_handler wrapper_body
         apply_cont_continuations ac_continuation ac_trap_action] in Hz, HK.
    assert (H1 : k ∉ DK ∧ k ∉ E) by (apply HK; in_tac).
    assert (H2 : ap_exn_continuation ap ∉ DK
                 ∧ ap_exn_continuation ap ∉ E) by (apply HK; in_tac).
    apply rv_call_wraps with (id := id) (ci := ci); try assumption.
    + apply call_ok_u_MH; [ | exact Hok ].
      rewrite <- (vars_apply_with_continuation ap wc). sub_tac Hz.
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hk Hin) | exact (proj2 H1 Hin) ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H1)).
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_call_over *)
    intros D ap f Hf Hpf Hkind Hrem Hargs Hextra Hk Hx E Hz HK.
    cbn [variables_of continuations_of continuations_in_apply] in Hz, HK.
    destruct (apply_vars ok ap Hz) as (Hc & Ha & He).
    assert (H1 := HK _ (or_introl eq_refl)).
    assert (H2 := HK _ (or_intror (or_introl eq_refl))).
    apply rv_call_over with (f := f); try assumption.
    + rewrite plain_variable_MH; [ exact Hpf | ].
      apply Hc. rewrite Hf. left. reflexivity.
    + rewrite plain_simples_MH; assumption.
    + rewrite plain_simples_MH; assumption.
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hk Hin) | exact (proj2 H1 Hin) ].
    + intros Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hx Hin) | exact (proj2 H2 Hin) ].
    + exact (no_carriers_out _ (proj1 H1)).
    + exact (no_carriers_out _ (proj1 H2)).
  - (* rr_handlers_nil *)
    intros D E _ _. apply rv_handlers_nil.
  - (* rr_handlers_cons *)
    intros D k ps md h h' hs hs' Hps Hh IHh Hhs IHhs E Hz HK.
    cbn [flat_map snd fst variables_in_handler continuations_in_handler]
      in Hz, HK.
    assert (Hk0 : k ∉ DK ∧ k ∉ E) by (apply HK; left; reflexivity).
    apply rv_handlers_cons.
    + apply params_fit_out; [ exact (proj1 Hk0) | sub_tac Hz | exact Hps ].
    + apply IHh; [ sub_tac Hz | ].
      intros k' Hin. apply HK. right. apply in_or_app. left. exact Hin.
    + apply IHhs; [ sub_tac Hz | ].
      intros k' Hin. apply HK. right. apply in_or_app. right. exact Hin.
  - (* rr_bindings_nil *)
    intros _ _. apply rv_bindings_nil.
  - (* rr_bindings_symbol *)
    intros b bs bs' Hb Hbs IHbs Hz HK. cbn [flat_map] in Hz, HK.
    apply rv_bindings_symbol.
    + rewrite local_binding_MH; [ exact Hb | sub_tac Hz ].
    + apply IHbs; [ sub_tac Hz | ].
      intros k Hin. apply HK. apply in_or_app. right. exact Hin.
  - (* rr_bindings_deleted *)
    intros id bs bs' Hbs IHbs Hz HK. cbn [flat_map] in Hz, HK.
    apply rv_bindings_deleted. apply IHbs; [ sub_tac Hz | ].
    intros k Hin. apply HK. apply in_or_app. right. exact Hin.
  - (* rr_bindings_code *)
    intros id c c' ci bs bs' Hframe Hb IHb Hbs IHbs Hz HK.
    cbn [flat_map variables_in_binding continuations_in_binding] in Hz, HK.
    destruct c as [params mc ret exn md body].
    cbn [variables_in_code continuations_in_code code_body
         code_return_continuation code_exn_continuation code_params
         code_my_closure] in *.
    assert (Hret : ret ∉ DK) by (apply HK; left; reflexivity).
    assert (Hexn : exn ∉ DK) by (apply HK; right; left; reflexivity).
    assert (Hbody : ∀ k, k ∈ continuations_of body -> k ∉ DK)
      by (intros k Hin; apply HK; right; right; apply in_or_app; left;
          exact Hin).
    eapply rv_bindings_code.
    + apply code_frame_MH; [ | exact Hframe ].
      intros z Hin. cbn [code_my_closure code_params] in Hin.
      destruct Hin as [<- | Hin]; apply Hz; [ left; reflexivity | ].
      right. apply in_or_app. left. apply in_or_app. left. exact Hin.
    + split; [ exact (no_carriers_out _ Hret) | ].
      split; [ exact (no_carriers_out _ Hexn) | ].
      split; [ intros p Hp; apply Hz; right; apply in_or_app; left;
               apply in_or_app; left; exact Hp | ].
      apply Hz. left. reflexivity.
    + apply IHb; [ sub_tac Hz | ].
      intros k Hin. exact (conj (Hbody k Hin) (Hbody k Hin)).
    + intros k Hin.
      destruct (proj1 (rr_shape M CH CS RCH W REM) _ _ _ Hb) as [Hfc _].
      destruct (Hfc k Hin) as [Hin' | Hin'].
      * apply Hbody.
        exact (FlambdaRenameApartProofs.free_continuations_in_continuations_of
                 body k Hin').
      * unfold code_dead in Hin'. cbn [code_return_continuation] in Hin'.
        destruct (ci_never ci); [ | destruct Hin' ].
        destruct Hin' as [<- | []]. exact Hret.
    + apply IHbs; [ sub_tac Hz | ].
      intros k Hin. apply HK. apply in_or_app. right. exact Hin.
Qed.

End Lift.

(* ======================================================================== *)
(* The names of a call of the first rebuild                                 *)
(* ======================================================================== *)

(* A call of the first rebuild has the variables of the call it rebuilds,
   and names of its wrapper from [ff]; its continuations are those of the
   call, and [ff]. *)

Lemma names_from_ge' (n : nat) :
  ∀ p x : positive,
    x ∈ FlambdaFreshQuantifierSpec.names_from n p -> (p <= x)%positive.
Proof.
  induction n as [ | n IH]; intros p x H; cbn in H; [ destruct H | ].
  destruct H as [<- | H]; [ lia | specialize (IH (Pos.succ p) x H); lia ].
Qed.

Lemma vars_simples_app (l l' : list simple) :
  variables_in_simples (l ++ l')
  = variables_in_simples l ++ variables_in_simples l'.
Proof. unfold variables_in_simples. apply flat_map_app. Qed.

Lemma vars_simples_incl (l l' : list simple) :
  incl l l' -> incl (variables_in_simples l) (variables_in_simples l').
Proof.
  intros H z Hz. unfold variables_in_simples in *.
  apply in_flat_map in Hz as (s & Hs & Hz). apply in_flat_map.
  exists s. split; [ exact (H s Hs) | exact Hz ].
Qed.

Lemma filter_kept_incl {A : Type} (mask : list bool) (l : list A) :
  incl (filter_kept mask l) l.
Proof.
  revert mask. induction l as [ | a l IH]; intros mask x Hx;
    [ destruct Hx | ].
  destruct mask as [ | [ | ] mask]; cbn [filter_kept] in Hx.
  - destruct Hx as [-> | Hx]; [ left; reflexivity | right; exact (IH [] x Hx) ].
  - destruct Hx as [-> | Hx];
      [ left; reflexivity | right; exact (IH mask x Hx) ].
  - right. exact (IH mask x Hx).
Qed.

Section CallNames.

Variable sol : solution.

Lemma rewrite_simple_vars (en : rebuild_env) (s : simple) :
  incl (variables_in_simple (rewrite_simple sol en s)) (variables_in_simple s).
Proof.
  destruct s as [x | sym | c]; cbn [rewrite_simple]; [ | | intros z [] ].
  - destruct (is_var_used sol x _); [ intros z H; exact H | intros z [] ].
  - destruct (is_symbol_used sol sym); intros z [].
Qed.

Lemma rewrite_simples_vars (en : rebuild_env) (l : list simple) :
  incl (variables_in_simples (map (rewrite_simple sol en) l))
    (variables_in_simples l).
Proof.
  intros z Hz. unfold variables_in_simples in *.
  apply in_flat_map in Hz as (s & Hs & Hz).
  apply in_map_iff in Hs as (s0 & <- & Hs0).
  apply in_flat_map. exists s0. split; [ exact Hs0 | ].
  exact (rewrite_simple_vars en s0 z Hz).
Qed.

Lemma mask_arguments_vars (en : rebuild_env) (mask : list bool)
    (args : list simple) :
  incl (variables_in_simples (mask_arguments en mask args))
    (variables_in_simples args).
Proof.
  revert mask. induction args as [ | a args IH]; intros mask z Hz;
    [ destruct Hz | ].
  unfold variables_in_simples in *.
  destruct mask as [ | keep mask]; cbn [mask_arguments flat_map] in Hz |- *;
    apply in_app_or in Hz as [Hz | Hz];
    try (apply in_or_app; right; exact (IH _ z Hz)).
  - apply in_or_app. left. exact Hz.
  - apply in_or_app. left. destruct keep; [ exact Hz | ].
    destruct a; cbn in Hz; destruct Hz.
Qed.

Lemma get_args_with_kinds_vars (en : rebuild_env)
    (ds : list param_decision) (args : list simple) :
  incl (variables_in_simples (map fst (get_args_with_kinds sol en ds args)))
    (variables_in_simples args).
Proof.
  intros z Hz. unfold variables_in_simples, get_args_with_kinds in *.
  apply in_flat_map in Hz as (s & Hs & Hz).
  apply in_map_iff in Hs as ([s0 kind] & <- & Hs0).
  apply in_flat_map in Hs0 as ([a d] & Hin & Hs0).
  destruct d as [kind' | ]; [ | destruct Hs0 ].
  destruct Hs0 as [Heq | []]. injection Heq as <- <-.
  apply in_flat_map. exists a.
  split; [ exact (in_combine_l _ _ _ _ Hin) | ].
  exact (rewrite_simple_vars en a z Hz).
Qed.

Lemma group_by_sizes_incl {A : Type} (sizes : list nat) :
  ∀ (l : list A) (g : list A), g ∈ group_by_sizes sizes l -> incl g l.
Proof.
  induction sizes as [ | n sizes IH]; intros l g Hg; [ destruct Hg | ].
  cbn [group_by_sizes] in Hg. rewrite <- (firstn_skipn n l).
  destruct Hg as [<- | Hg]; intros x Hx; apply in_or_app;
    [ left; exact Hx | right; exact (IH _ g Hg x Hx) ].
Qed.

Lemma rebuild_exn_extra_vars (en : rebuild_env) (ap : apply_expr) :
  incl (variables_in_simples (map fst (rebuild_exn_extra_args sol en ap)))
    (variables_in_simples (exn_extra_simples ap)).
Proof.
  unfold rebuild_exn_extra_args, exn_extra_simples.
  assert (Hm : incl
                 (variables_in_simples
                    (map fst (map (fun '(s, kind) => (rewrite_simple sol en s,
                                                      kind))
                                (ap_exn_extra_args ap))))
                 (variables_in_simples (map fst (ap_exn_extra_args ap)))).
  { rewrite map_map.
    replace (map (fun x => fst (let '(s, kind) := x in
                                 (rewrite_simple sol en s, kind)))
               (ap_exn_extra_args ap))
      with (map (rewrite_simple sol en) (map fst (ap_exn_extra_args ap)))
      by (rewrite map_map; apply map_ext; intros [s k]; reflexivity).
    apply rewrite_simples_vars. }
  destruct (lookup _ _) as [mask | ]; [ | exact Hm ].
  intros z Hz. apply Hm. revert z Hz. apply vars_simples_incl.
  intros s Hs. apply in_map_iff in Hs as (x & <- & Hx).
  apply in_map. exact (filter_kept_incl _ _ x Hx).
Qed.

Lemma rebuild_arguments_vars (F : facts) (en : rebuild_env) (ap : apply_expr) :
  incl (variables_in_simples (rebuild_arguments F sol en ap))
    (variables_in_simples (ap_args ap)).
Proof.
  unfold rebuild_arguments. destruct (ap_callee ap);
    [ apply mask_arguments_vars | apply mask_arguments_vars
    | apply rewrite_simples_vars ].
Qed.

Lemma variables_in_apply_incl (ap ap' : apply_expr) :
  ap_callee ap' = ap_callee ap ->
  incl (variables_in_simples (ap_args ap'))
    (variables_in_simples (ap_args ap)) ->
  incl (variables_in_simples (exn_extra_simples ap'))
    (variables_in_simples (exn_extra_simples ap)) ->
  incl (variables_in_apply ap') (variables_in_apply ap).
Proof.
  intros Hc Ha He z Hz. unfold variables_in_apply in *. rewrite Hc in Hz.
  apply in_app_or in Hz as [Hz | Hz]; [ apply in_or_app; left; exact Hz | ].
  apply in_or_app. right.
  apply in_app_or in Hz as [Hz | Hz]; apply in_or_app;
    [ left; exact (Ha z Hz) | right; exact (He z Hz) ].
Qed.

Lemma vars_map_var (ps : list variable) :
  variables_in_simples (map Var ps) = ps.
Proof.
  induction ps as [ | p ps IH]; [ reflexivity | ].
  unfold variables_in_simples in *. cbn [map flat_map variables_in_simple].
  rewrite IH. reflexivity.
Qed.

Lemma wrapper_args_ge (next : positive) (mask : list bool)
    (fd : list (param_decision * flambda_kind)) :
  ∀ z, z ∈ variables_in_simples (wrapper_args next mask fd) ->
       (next <= z)%positive.
Proof.
  revert next mask. induction fd as [ | [d kind] fd IH];
    intros next [ | keep mask] z Hz; cbn [wrapper_args] in Hz;
    try destruct Hz.
  destruct d as [kind' | ]; rewrite vars_simples_app in Hz;
    apply in_app_or in Hz as [Hz | Hz].
  - destruct keep; cbn in Hz; [ destruct Hz as [<- | []]; lia | destruct Hz ].
  - specialize (IH (Pos.succ next) mask z Hz). lia.
  - destruct keep; cbn in Hz; destruct Hz.
  - exact (IH next mask z Hz).
Qed.

End CallNames.

Section CallNames2.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable pdc : bool.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable ff : positive.
Variable types : subkinds_rewriting.

Lemma groups_vars (en : rebuild_env) (a : arity) (args : list simple)
    (pds : list param_decision) :
  incl
    (variables_in_simples
       (flat_map (map fst)
          (map (fun '(args, decisions) =>
                  get_args_with_kinds sol en decisions args)
             (combine (group_by_parameter a args)
                (group_by_parameter a pds)))))
    (variables_in_simples args).
Proof.
  intros z Hz. unfold variables_in_simples in Hz.
  apply in_flat_map in Hz as (s & Hs & Hz).
  apply in_flat_map in Hs as (g & Hg & Hs).
  apply in_map_iff in Hg as ([ga gd] & <- & Hin).
  pose proof (in_combine_l _ _ _ _ Hin) as Hga.
  assert (Hs' : z ∈ variables_in_simples ga).
  { apply (get_args_with_kinds_vars sol en gd ga). unfold variables_in_simples.
    apply in_flat_map. exists s. split; [ exact Hs | exact Hz ]. }
  exact (vars_simples_incl _ _ (group_by_sizes_incl _ args ga Hga) z Hs').
Qed.

(* The names of a call of the first rebuild. *)
Lemma rebuild_apply_cc_names (en : rebuild_env) (ap : apply_expr) :
  (∀ z : variable,
     z ∈ variables_of
           (rebuild_apply_cc F sol cannot_change code_deps pdc unit_code_ids
              codes ff types en ap) ->
     z ∈ variables_in_apply ap ∨ (ff <= z)%positive)
  ∧ (∀ k : continuation,
       k ∈ continuations_of
             (rebuild_apply_cc F sol cannot_change code_deps pdc unit_code_ids
                codes ff types en ap) ->
       k = ap_continuation ap ∨ k = ap_exn_continuation ap ∨ k = ff).
Proof.
  unfold rebuild_apply_cc.
  destruct (apply_calling_convention_change _ _ _ _ _ _ ap) as [ | pds rds ].
  - unfold rebuild_apply. destruct (_ || _); [ split; intros _ [] | ].
    unfold make_apply_wrapper.
    set (ap' := {| ap_callee := ap_callee ap; ap_call_kind := _;
                   ap_args := rebuild_arguments F sol en ap;
                   ap_continuation := ap_continuation ap;
                   ap_exn_continuation := ap_exn_continuation ap;
                   ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
                   ap_args_arity := _; ap_return_arity := _ |}).
    assert (Hv : incl (variables_in_apply ap') (variables_in_apply ap)).
    { apply variables_in_apply_incl; [ reflexivity | | ].
      - apply rebuild_arguments_vars.
      - apply rebuild_exn_extra_vars. }
    destruct (lookup (ap_continuation ap') (env_conts en)) as [mask | ];
      [ destruct (forallb _ mask) | ];
      cbn [variables_of continuations_of variables_in_handler
           continuations_in_handler variables_in_apply_cont
           continuations_in_apply apply_cont_continuations ac_args
           ac_continuation ac_trap_action].
    + split; [ intros z Hz; left; exact (Hv z Hz) | ].
      intros k [<- | [<- | []]]; [ left | right; left ]; reflexivity.
    + split.
      * intros z Hz. apply in_app_or in Hz as [Hz | Hz];
          [ apply in_app_or in Hz as [Hz | Hz] | ].
        -- right. exact (names_from_ge' _ _ _ Hz).
        -- right. pose proof (vars_simples_incl _ _ (filter_kept_incl _ _)
                                z Hz) as Hz'.
           rewrite vars_map_var in Hz'. exact (names_from_ge' _ _ _ Hz').
        -- left. exact (Hv z Hz).
      * intros k [<- | Hk]; [ right; right; reflexivity | ].
        apply in_app_or in Hk as [[<- | []] | [<- | [<- | []]]];
          [ left | right; right | right; left ]; reflexivity.
    + split; [ intros z Hz; left; exact (Hv z Hz) | ].
      intros k [<- | [<- | []]]; [ left | right; left ]; reflexivity.
  - destruct (_ || _); [ split; intros _ [] | ].
    unfold make_apply_wrapper_cc.
    set (ap' := {| ap_callee := ap_callee ap; ap_call_kind := _;
                   ap_args := _;
                   ap_continuation := ap_continuation ap;
                   ap_exn_continuation := ap_exn_continuation ap;
                   ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
                   ap_args_arity := _; ap_return_arity := _ |}).
    assert (Hv : incl (variables_in_apply ap') (variables_in_apply ap)).
    { apply variables_in_apply_incl; [ reflexivity | | ].
      - apply groups_vars.
      - apply rebuild_exn_extra_vars. }
    destruct (forallb _ _);
      cbn [variables_of continuations_of variables_in_handler
           continuations_in_handler variables_in_apply_cont
           continuations_in_apply apply_cont_continuations ac_args
           ac_continuation ac_trap_action].
    + split; [ intros z Hz; left; exact (Hv z Hz) | ].
      intros k [<- | [<- | []]]; [ left | right; left ]; reflexivity.
    + split.
      * intros z Hz. apply in_app_or in Hz as [Hz | Hz];
          [ apply in_app_or in Hz as [Hz | Hz] | ].
        -- right. exact (names_from_ge' _ _ _ Hz).
        -- right. exact (wrapper_args_ge _ _ _ z Hz).
        -- left. exact (Hv z Hz).
      * intros k [<- | Hk]; [ right; right; reflexivity | ].
        apply in_app_or in Hk as [[<- | []] | [<- | [<- | []]]];
          [ left | right; right | right; left ]; reflexivity.
Qed.

End CallNames2.

(* ======================================================================== *)
(* Shapes                                                                   *)
(* ======================================================================== *)

Lemma shapes_eqb_eq (shs shs' : shape) :
  shapes_eqb shs shs' = true -> shapes_eq shs shs'.
Proof.
  unfold shapes_eqb. intros H n.
  destruct (Nat.lt_ge_cases n (Nat.max (length shs) (length shs')))
    as [Hlt | Hge].
  - rewrite forallb_forall in H.
    apply repr_option_eqb_eq. apply H. apply in_seq. lia.
  - rewrite !nth_overflow by lia. reflexivity.
Qed.

Lemma is_none_eq {A : Type} (o : option A) : is_none o = true -> o = None.
Proof. destruct o; [ discriminate | reflexivity ]. Qed.

Lemma pshape_eqb_none (o : option shape) :
  pshape_eqb None o = true -> o = None.
Proof. destruct o; [ discriminate | reflexivity ]. Qed.

(* ======================================================================== *)
(* The construction                                                         *)
(* ======================================================================== *)

Section RebuildsV.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable pdc : bool.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
Variable my_closures : finite_map variable.
Variable ff ffu : positive.
Variable noted : symbol -> Prop.
Variable deps : closure_dep -> Prop.
Variable cds : finite_map code_dep.
Variable kept_slots : value_slot -> bool.
Variable codes0 : list (code_id * code).
Variable symbols : list symbol.
Variable is_local : field -> bool.
Variable nr : code_id -> bool.
Variable types : subkinds_rewriting.
Variable reach : bool -> variable -> code_id -> bool.
Variable rem : code_id -> bool.
Variable up : code_id -> bool.
Variable callp : finite_map (list decision * bool) -> apply_expr -> bool.
Variable held : finite_map shape.
Variable held_conts : finite_map pshapes.
Hypothesis sol_closed : closed is_local (graph_of_facts F) sol.
Hypothesis local_slots : is_local_slots_only is_local.
Hypothesis fields_read : ∀ (x : variable) (fields : unboxed_fields)
    (f : field) (u : unboxed_field),
  fields_of unboxed x = Some fields -> (f, u) ∈ fields ->
  ∃ w base : node,
    g_accessor (graph_of_facts F) w f base
    ∧ s_usages sol (Node_variable x) base = true
    ∧ s_has_usage sol w = true.
Hypothesis reads_found : ∀ (x y : variable) (kind : flambda_kind)
    (f : field) (fields : unboxed_fields),
  fields_of unboxed x = None -> fields_of unboxed y = Some fields ->
  g_accessor (graph_of_facts F) (Node_variable x) f (Node_variable y) ->
  is_block_like_field f = true ->
  is_dead_var sol x kind = false -> is_var_used sol x kind = true ->
  kind = Value ∨ (∃ nk : naked_number_kind, kind = Naked_number nk) ->
  ∃ v : variable, Keyed.lookup field_eqb f fields = Some (Not_unboxed v).
(* The carriers are neither unboxed nor changed nor the variables of
   fields, and are not names of the wrappers. *)
Hypothesis held_ok : ∀ (x : variable) (shs : shape),
  lookup x held = Some shs ->
  fields_of unboxed x = None
  ∧ changed_of_node changed (Node_variable x) = None
  ∧ among x (field_variables unboxed) = false
  ∧ (x < ff)%positive.
(* No continuation of [held_conts] is that of a wrapper. *)
Hypothesis held_conts_ff : ∀ k : continuation,
  k ∈ map fst held_conts -> k <> ff.

Local Abbreviation edges ctx ce e :=
  (FlambdaReaperFlowProofs.expr_edges (graph_of_facts F) noted deps cds
     kept_slots codes0 symbols True False ctx ce e).
Local Abbreviation sol_u := (solution_without_unboxed sol unboxed).
Local Abbreviation fresh z := (among z (field_variables unboxed) = false).
Local Abbreviation MM := (M' unboxed changed).
Local Abbreviation CH := (CHf unboxed changed).
Local Abbreviation CSf' :=
  (CSf sol cannot_change code_deps unit_code_ids codes unboxed changed
     my_closures nr up).
Local Abbreviation M2 := (MH MM held).
Local Abbreviation CV := (fun x : variable => lookup x held).
Local Abbreviation KS := (kshapes held_conts).
Local Abbreviation DK := (map fst held_conts).
Local Abbreviation RV D p q :=
  (rv M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS DK D p q).
Local Abbreviation RVh D hs hs' :=
  (rv_handlers M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS DK D hs
     hs').
Local Abbreviation reprh kinds C e :=
  (repr_expr_h F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up callp held held_conts kinds C e).
Local Abbreviation live e := (live_conts F sol code_deps codes e).
Local Abbreviation cc en e :=
  (cc_rebuild F sol cannot_change code_deps pdc unit_code_ids codes ff types
     en e).
Local Abbreviation uu enu e :=
  (u_rebuild F sol cannot_change code_deps pdc unit_code_ids codes unboxed
     changed ffu types enu e).
Local Abbreviation hoc e := (held_out_of_code held held_conts e = true).

Lemma held_M (x : variable) (shs : shape) :
  lookup x held = Some shs -> fields_of MM x = None.
Proof.
  intros H. destruct (held_ok x shs H) as (H1 & H2 & _).
  rewrite fields_of_M'. rewrite H2. exact H1.
Qed.

(* A name of [MM] that is plain there and no carrier is plain in [M2]. *)
Lemma plain_variable_M2 (z : variable) :
  lookup z held = None -> plain_variable MM z = true ->
  plain_variable M2 z = true.
Proof. intros H Hp. rewrite plain_variable_MH by exact H. exact Hp. Qed.

Lemma plain_simple_M2 (s : simple) :
  not_held held s = true -> plain_simple MM s = true ->
  plain_simple M2 s = true.
Proof.
  intros H Hp. rewrite plain_simple_MH; [ exact Hp | ].
  intros z Hz. destruct s as [x | | ]; [ | destruct Hz | destruct Hz ].
  destruct Hz as [<- | []]. cbn [not_held] in H.
  destruct (lookup x held); [ discriminate H | reflexivity ].
Qed.

Lemma not_held_rewrite (en : rebuild_env) (a : simple) :
  not_held held a = true -> not_held held (rewrite_simple sol en a) = true.
Proof.
  destruct a as [x | sym | c]; cbn [rewrite_simple]; intros H.
  - destruct (is_var_used sol x _); [ exact H | reflexivity ].
  - destruct (is_symbol_used sol sym); reflexivity.
  - exact H.
Qed.

(* Arguments of a continuation, rewritten by the first rebuild, that fit
   the shapes of its parameters. *)
Lemma args_fit_rewrite (en : rebuild_env) (os : pshapes) (args : list simple) :
  args_fit_b sol held (env_kinds en) os args = true ->
  forallb (plain_simple MM) (map (rewrite_simple sol en) args) = true ->
  args_fit M2 CV os (map (rewrite_simple sol en) args).
Proof.
  revert os. induction args as [ | a args IH]; intros os Hfit Hplain;
    [ intros n s Hs; destruct n; discriminate Hs | ].
  cbn [args_fit_b] in Hfit. apply andb_true_iff in Hfit as [Ha Hfit].
  cbn [map forallb] in Hplain. apply andb_true_iff in Hplain as [Hpa Hplain].
  intros [ | n] s Hs; cbn [map nth_error] in Hs.
  - injection Hs as <-. cbn [nth].
    destruct os as [ | o os]; cbn [hd] in Ha |- *.
    + apply plain_simple_M2; [ exact (not_held_rewrite en a Ha) | exact Hpa ].
    + destruct o as [shs | ].
      * destruct a as [y | | ]; try discriminate Ha.
        destruct (lookup y held) as [shs' | ] eqn:Hy; [ | discriminate Ha ].
        apply andb_true_iff in Ha as [Heq Hused].
        cbn [rewrite_simple]. unfold used_in in Hused.
        unfold kind_of_variable. rewrite Hused.
        exists y, shs'. split; [ reflexivity | split; [ exact Hy | ] ].
        exact (shapes_eqb_eq _ _ Heq).
      * apply plain_simple_M2;
          [ exact (not_held_rewrite en a Ha) | exact Hpa ].
  - pose proof (IH (tl os) Hfit Hplain n s Hs) as H'.
    destruct os as [ | o os]; [ destruct n; exact H' | exact H' ].
Qed.

(* Parameters kept of the shapes of their continuation. *)
Lemma params_fit_kept (os : pshapes) (ps : list variable) :
  params_fit_b held os ps = true ->
  forallb (plain_variable MM) ps = true ->
  params_fit M2 CV os ps.
Proof.
  revert os. induction ps as [ | p ps IH]; intros os Hfit Hplain;
    [ intros n z Hz; destruct n; discriminate Hz | ].
  cbn [params_fit_b] in Hfit. apply andb_true_iff in Hfit as [Hp Hfit].
  cbn [forallb] in Hplain. apply andb_true_iff in Hplain as [Hpp Hplain].
  intros [ | n] z Hz; cbn [nth_error] in Hz.
  - injection Hz as <-. cbn [nth].
    destruct os as [ | o os]; cbn [hd] in Hp |- *.
    + apply plain_variable_M2; [ exact (pshape_eqb_none _ Hp) | exact Hpp ].
    + destruct o as [shs | ].
      * destruct (lookup p held) as [shs' | ] eqn:Hl; [ | discriminate Hp ].
        exists shs'. split; [ reflexivity | exact (shapes_eqb_eq _ _ Hp) ].
      * apply plain_variable_M2;
          [ exact (pshape_eqb_none _ Hp) | exact Hpp ].
  - pose proof (IH (tl os) Hfit Hplain n z Hz) as H'.
    destruct os as [ | o os]; [ destruct n; exact H' | exact H' ].
Qed.

Lemma filter_kept_keeps {A : Type} (ds : list decision) (l : list A) :
  forallb keeps ds = true -> filter_kept (map is_kept_decision ds) l = l.
Proof.
  revert l. induction ds as [ | d ds IH]; intros l H.
  - cbn [map]. clear H. induction l as [ | a l IHl]; [ reflexivity | ].
    cbn [filter_kept]. f_equal. exact IHl.
  - destruct l as [ | a l]; [ reflexivity | ].
    cbn [forallb] in H. apply andb_true_iff in H as [Hd H].
    destruct d as [[k | ] | | ]; try discriminate Hd.
    cbn [map is_kept_decision is_kept filter_kept]. f_equal. exact (IH l H).
Qed.

(* The arguments that the first rebuild keeps of an [Apply_cont] of the
   fragment fit the shapes of the parameters of its continuation. *)
Lemma rewritten_args_fit (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ac ac' : apply_cont) :
  cinv C en enu ->
  held_apply_cont_ok sol unboxed changed held held_conts (env_kinds en) C ac
  = true ->
  (∀ z, z ∈ variables_in_apply_cont ac -> fresh z) ->
  rewrite_apply_cont sol en ac = Some ac' ->
  args_fit M2 CV (KS (ac_continuation ac')) (ac_args ac').
Proof.
  intros Hci Hok Hz Hac. unfold held_apply_cont_ok in Hok.
  apply andb_true_iff in Hok as [Hok Hfit].
  destruct (rewrite_apply_cont_c sol unboxed changed C en enu ac Hci Hok Hz)
    as [_ Hplain].
  pose proof (Hplain ac' Hac) as Hp. clear Hplain.
  unfold rewrite_apply_cont in Hac. destruct (existsb _ _);
    [ discriminate Hac | ].
  injection Hac as <-. cbn [ac_args ac_continuation] in Hp |- *.
  unfold apply_cont_ok_w in Hok. apply andb_true_iff in Hok as [_ HC].
  set (k := ac_continuation ac) in *.
  destruct (lookup k C) as [[ds b] | ] eqn:Hk.
  - assert (Hb : b = true ∨ ds <> []).
    { destruct b; [ left; reflexivity | right ].
      destruct ds; [ discriminate HC | discriminate ]. }
    destruct (ci_app _ _ _ Hci k ds b Hk Hb) as (_ & Hconts & _).
    destruct Hconts as [Hm | [Hm Hkeeps]]; rewrite Hm in Hp |- *.
    + rewrite FlambdaReaperRebuildProofs.filter_kept_map in Hp |- *.
      exact (args_fit_rewrite en _ _ Hfit Hp).
    + rewrite (filter_kept_keeps ds _ Hkeeps) in Hfit.
      exact (args_fit_rewrite en _ _ Hfit Hp).
  - destruct (ci_out _ _ _ Hci k Hk) as [_ Hm]. rewrite Hm in Hp |- *.
    exact (args_fit_rewrite en _ _ Hfit Hp).
Qed.

Lemma apply_cont_rebuilt_v (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ac : apply_cont)
    (D : list continuation) :
  cinv C en enu ->
  held_apply_cont_ok sol unboxed changed held held_conts (env_kinds en) C ac
  = true ->
  (∀ z, z ∈ variables_in_apply_cont ac -> fresh z) ->
  dead_in D (live_apply_cont sol ac) ->
  RV D (rebuild_apply_cont sol en ac) (rebuild_apply_cont_u sol unboxed enu ac).
Proof.
  intros Hci Hok Hz HD.
  pose proof Hok as Hok'. unfold held_apply_cont_ok in Hok'.
  apply andb_true_iff in Hok' as [Hok' _].
  destruct (rewrite_apply_cont_c sol unboxed changed C en enu ac Hci Hok' Hz)
    as [Heq _].
  unfold rebuild_apply_cont, rebuild_apply_cont_u. rewrite Heq.
  destruct (rewrite_apply_cont sol en ac) as [ac' | ] eqn:Hac;
    [ | apply rv_invalid ].
  destruct (rewrite_apply_cont_live sol en ac ac' Hac) as [Hk Hl].
  apply rv_apply_cont.
  - exact (rewritten_args_fit C en enu ac ac' Hci Hok Hz Hac).
  - rewrite Hk. intros Hin. exact (HD _ Hin Hl).
Qed.

Lemma switch_rebuilt_v (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) :
  cinv C en enu -> plain_c unboxed changed scrutinee = true ->
  not_held held scrutinee = true ->
  forallb
    (fun '(_, ac) =>
       held_apply_cont_ok sol unboxed changed held held_conts (env_kinds en) C
         ac)
    arms
  = true ->
  (∀ z, z ∈ variables_of (Switch scrutinee arms) -> fresh z) ->
  ∀ D : list continuation,
    dead_in D (live (Switch scrutinee arms)) ->
    RV D (rebuild_switch sol en scrutinee arms)
      (rebuild_switch_u sol unboxed enu scrutinee arms).
Proof.
  intros Hci Hs Hsh Harms Hz D HD. cbn [variables_of] in Hz.
  assert (Hsz : ∀ z, z ∈ variables_in_simple scrutinee -> fresh z)
    by (intros z H; apply Hz, in_or_app; left; exact H).
  assert (Hin : ∀ d ac, (d, ac) ∈ Keyed.compact Z.eqb arms ->
            held_apply_cont_ok sol unboxed changed held held_conts
              (env_kinds en) C ac = true
            ∧ (∀ z, z ∈ variables_in_apply_cont ac -> fresh z)
            ∧ dead_in D (live_apply_cont sol ac)).
  { intros d ac H.
    apply (keyed_in_compact Z.eqb
             (fun a b => conj (proj1 (Z.eqb_eq a b))
                            (proj2 (Z.eqb_eq a b))))
      in H.
    apply (keyed_lookup_in Z.eqb
             (fun a b => conj (proj1 (Z.eqb_eq a b))
                            (proj2 (Z.eqb_eq a b))))
      in H.
    rewrite forallb_forall in Harms. split; [ exact (Harms _ H) | ].
    split.
    - intros z Hz'. apply Hz, in_or_app. right. apply in_flat_map.
      exists (d, ac). split; assumption.
    - eapply dead_in_incl; [ | exact HD ]. intros k Hk.
      cbn [live_conts]. apply in_flat_map. exists (d, ac).
      split; assumption. }
  unfold rebuild_switch, rebuild_switch_u.
  set (arms' := Keyed.compact Z.eqb arms) in *.
  assert (Heq : flat_map
                  (fun '(d, ac) =>
                     match rewrite_apply_cont_u sol unboxed enu ac with
                     | Some ac => [(d, ac)]
                     | None => []
                     end) arms'
                = flat_map
                    (fun '(d, ac) =>
                       match rewrite_apply_cont sol en ac with
                       | Some ac => [(d, ac)]
                       | None => []
                       end) arms').
  { apply flat_map_ext_in'. intros [d ac] Hda.
    destruct (Hin d ac Hda) as (Hok & Hz' & _).
    unfold held_apply_cont_ok in Hok. apply andb_true_iff in Hok as [Hok _].
    rewrite (proj1 (rewrite_apply_cont_c sol unboxed changed C en enu ac Hci
                      Hok Hz')).
    reflexivity. }
  rewrite Heq.
  destruct (Keyed.is_empty _); [ apply rv_invalid | ].
  rewrite (rewrite_c sol unboxed changed (ue_env enu) scrutinee Hs Hsz).
  rewrite (rewrite_simple_kinds sol (ue_env enu) en scrutinee
             (ci_kinds _ _ _ Hci)).
  apply rv_switch.
  - apply plain_simple_M2; [ exact (not_held_rewrite en _ Hsh) | ].
    apply (rewrite_plain_M' sol unboxed changed).
    exact (plain_c_M' unboxed changed scrutinee Hs Hsz).
  - intros [d ac'] Hda. cbn [snd].
    apply in_flat_map in Hda as ([d0 ac0] & H0 & Hda).
    destruct (rewrite_apply_cont sol en ac0) as [ac1 | ] eqn:Hr;
      [ | destruct Hda ].
    destruct Hda as [Heq' | []]. injection Heq' as <- <-.
    destruct (Hin d0 ac0 H0) as (Hok & Hz' & _).
    exact (rewritten_args_fit C en enu ac0 ac1 Hci Hok Hz' Hr).
  - intros [d ac'] Hda. cbn [snd].
    apply in_flat_map in Hda as ([d0 ac0] & H0 & Hda).
    destruct (rewrite_apply_cont sol en ac0) as [ac1 | ] eqn:Hr;
      [ | destruct Hda ].
    destruct Hda as [Heq' | []]. injection Heq' as <- <-.
    destruct (Hin d0 ac0 H0) as (_ & _ & HD0).
    destruct (rewrite_apply_cont_live sol en ac0 ac1 Hr) as [Hk Hl].
    rewrite Hk. intros Hin'. exact (HD0 _ Hin' Hl).
Qed.

(* ------------------------------------------------------------------------ *)
(* The [Let]s of carriers                                                   *)
(* ------------------------------------------------------------------------ *)

Lemma rebuild_fields_vars (en : rebuild_env) (base : node) :
  ∀ (args : list simple) (i : nat),
    incl (variables_in_simples (rebuild_fields sol en base i args))
      (variables_in_simples args).
Proof.
  induction args as [ | a args IH]; intros i z Hz; [ destruct Hz | ].
  cbn [rebuild_fields] in Hz. unfold variables_in_simples in *.
  cbn [flat_map] in Hz |- *. apply in_app_or in Hz as [Hz | Hz].
  - apply in_or_app. left.
    destruct (field_used sol base _); [ | destruct Hz ].
    exact (rewrite_simple_vars sol en a z Hz).
  - apply in_or_app. right. exact (IH (S i) z Hz).
Qed.

Lemma rebuild_named_vars (en : rebuild_env) (x : variable) (d : named) :
  incl (variables_in_named (rebuild_named sol en x d)) (variables_in_named d).
Proof.
  intros z Hz.
  destruct d as [s | p args | id vs | slot decls vs | w s | fs w s | mf mt s];
    cbn [rebuild_named] in Hz; cbn [variables_in_named] in Hz |- *;
    try exact Hz; try exact (rewrite_simple_vars sol en s z Hz).
  revert Hz.
  repeat match goal with
         | |- context [match ?t with _ => _ end] => destruct t
         end;
    intros Hz; cbn [variables_in_named] in Hz;
    first
      [ exact (rewrite_simples_vars sol en args z Hz)
      | exact (rebuild_fields_vars en _ args 0 z Hz)
      | destruct Hz ].
Qed.

(* The fields of a block of a carrier, rebuilt, fit its shape. *)
Lemma block_fields_fit (en : rebuild_env) (x : variable) :
  ∀ (args : list simple) (i : nat) (shs : shape),
    block_fields_ok sol unboxed changed held (env_kinds en) x i shs args
    = true ->
    (∀ z, z ∈ variables_in_simples args -> fresh z) ->
    ∀ (n : nat) (s : simple),
      nth_error (rebuild_fields sol en (Node_variable x) i args) n = Some s ->
      field_arg_ok M2 CH (nth n shs None) s.
Proof.
  induction args as [ | a args IH]; intros i shs Hok Hz n s Hs;
    [ destruct n; discriminate Hs | ].
  cbn [block_fields_ok] in Hok.
  apply andb_true_iff in Hok as [Hok Hrest].
  apply andb_true_iff in Hok as [Hpn Hcase].
  apply andb_true_iff in Hpn as [Hpa Hna].
  assert (Haz : ∀ z, z ∈ variables_in_simple a -> fresh z)
    by (intros z H; apply Hz; unfold variables_in_simples; cbn [flat_map];
        apply in_or_app; left; exact H).
  destruct n as [ | n]; cbn [rebuild_fields nth_error] in Hs.
  - injection Hs as <-.
    destruct shs as [ | o shs]; cbn [hd] in Hcase; cbn [nth];
      [ | destruct o as [r | ] ].
    + destruct (field_used sol _ _) eqn:Hf; [ | reflexivity ].
      rewrite orb_false_r in Hcase.
      apply plain_simple_M2; [ exact (not_held_rewrite en a Hna) | ].
      apply (rewrite_plain_M' sol unboxed changed).
      apply (plain_c_M' unboxed changed a); [ | exact Haz ].
      unfold plain_c. rewrite Hpa. exact Hcase.
    + destruct a as [y | | ]; try discriminate Hcase.
      apply andb_true_iff in Hcase as [Hcase Hused].
      apply andb_true_iff in Hcase as [Hch Hf]. rewrite Hf.
      cbn [rewrite_simple]. unfold used_in in Hused. unfold kind_of_variable.
      rewrite Hused. exists y. split; [ reflexivity | ].
      rewrite (CHf_var unboxed changed y);
        [ | apply Haz; left; reflexivity ].
      apply repr_option_eqb_eq in Hch. exact Hch.
    + destruct (field_used sol _ _) eqn:Hf; [ | reflexivity ].
      rewrite orb_false_r in Hcase.
      apply plain_simple_M2; [ exact (not_held_rewrite en a Hna) | ].
      apply (rewrite_plain_M' sol unboxed changed).
      apply (plain_c_M' unboxed changed a); [ | exact Haz ].
      unfold plain_c. rewrite Hpa. exact Hcase.
  - assert (Hz' : ∀ z, z ∈ variables_in_simples args -> fresh z)
      by (intros z H; apply Hz; unfold variables_in_simples; cbn [flat_map];
          apply in_or_app; right; exact H).
    pose proof (IH (S i) (tl shs) Hrest Hz' n s Hs) as H'.
    destruct shs as [ | o shs]; [ destruct n; exact H' | exact H' ].
Qed.

Lemma block_fields_plain (kinds : finite_map flambda_kind) (x : variable) :
  ∀ (args : list simple) (i : nat) (shs : shape),
    block_fields_ok sol unboxed changed held kinds x i shs args = true ->
    forallb (FlambdaReaperUnboxingRefinesSpec.plain_simple unboxed) args
    = true.
Proof.
  induction args as [ | a args IH]; intros i shs H; [ reflexivity | ].
  cbn [block_fields_ok] in H. apply andb_true_iff in H as [H Hrest].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [Ha _].
  cbn [forallb]. rewrite Ha. exact (IH _ _ Hrest).
Qed.

Lemma named_plain_load (p : unary_primitive) (y : variable) :
  fields_of unboxed y = None -> fresh y ->
  named_plain unboxed (Prim (Unary p) [Var y]) = true.
Proof.
  intros Hy Hf. cbn [named_plain forallb plain_simple].
  unfold plain_variable, Keyed.is_bound. unfold fields_of in Hy.
  rewrite Hy, Hf. reflexivity.
Qed.

(* The [Let]s of [held_let_ok]: of a carrier, to a block or a carrier, or
   of a load from a carrier. *)
Lemma held_let_rebuilt (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  cinv C en enu ->
  held_let_ok sol unboxed changed held (env_kinds en) x d = true ->
  (∀ z, z ∈ x :: variables_in_named d -> fresh z) ->
  ∀ D : list continuation,
  (hoc (cc (bind_variables en [(x, kind)]) body) ->
   RV D (cc (bind_variables en [(x, kind)]) body)
     (uu (ubind_variables enu [(x, kind)]) body)) ->
  hoc (cc en (Let x kind d body)) ->
  RV D (cc en (Let x kind d body)) (uu enu (Let x kind d body)).
Proof.
  intros Hci Hok Hz D IHrv.
  assert (Hxf : fresh x) by (apply Hz; left; reflexivity).
  assert (Hdf : ∀ z, z ∈ variables_in_named d -> fresh z)
    by (intros z H; apply Hz; right; exact H).
  unfold cc_rebuild, u_rebuild in *. cbn [rebuild_expr_cc rebuild_expr_u].
  unfold is_pending_projection.
  rewrite (ci_proj _ _ _ Hci), (ci_proj_u _ _ _ Hci).
  rewrite (rebuild_named_kinds sol en (ue_env enu) x d
             (eq_sym (ci_kinds _ _ _ Hci))).
  unfold held_let_ok in Hok.
  destruct (lookup x held) as [shs | ] eqn:Hx.
  - destruct (held_ok x shs Hx) as (Hxu & Hxc & _ & _).
    change (unboxed_of_node unboxed (Node_variable x))
      with (fields_of unboxed x).
    rewrite Hxu, Hxc.
    destruct d as [s | p args | | | | | ]; try discriminate Hok.
    + destruct s as [y | | ]; try discriminate Hok.
      destruct (lookup y held) as [shs' | ] eqn:Hy; [ | discriminate Hok ].
      apply andb_true_iff in Hok as [Heq Hused].
      destruct (held_ok y shs' Hy) as (Hyu & _ & _ & _).
      cbn beta iota.
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind); [ | exact IHrv ].
      unfold rebuild_let_u. cbn [field_read].
      rewrite (named_plain_u sol unboxed (ue_env enu) x (Simple (Var y))).
      2: { cbn [named_plain plain_simple]. unfold plain_variable,
             Keyed.is_bound. unfold fields_of in Hyu. rewrite Hyu.
           rewrite (Hdf y (or_introl eq_refl)). reflexivity. }
      cbn [rebuild_named rewrite_simple]. unfold kind_of_variable.
      rewrite (ci_kinds _ _ _ Hci). unfold used_in in Hused. rewrite Hused.
      intros Hho.
      apply rv_alias_held with (shs := shs') (shs' := shs);
        [ exact Hy | exact Hx | exact (shapes_eqb_eq _ _ Heq)
        | exact (IHrv Hho) ].
    + destruct p as [p | p | p | p | p]; try discriminate Hok;
        destruct p as [[tag] | ]; try discriminate Hok.
      cbn beta iota.
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind); [ | exact IHrv ].
      unfold rebuild_let_u. cbn [field_read].
      rewrite (named_plain_u sol unboxed (ue_env enu) x _).
      2: { cbn [named_plain]. apply strong_simples; [ | exact Hdf ].
           exact (block_fields_plain _ _ _ _ _ Hok). }
      intros Hho. cbn [rebuild_named].
      apply rv_block with (shs := shs); [ exact Hx | | exact (IHrv Hho) ].
      intros n s Hs.
      rewrite <- (ci_kinds _ _ _ Hci) in Hok.
      exact (block_fields_fit (ue_env enu) x args 0 shs Hok Hdf n s Hs).
  - destruct d as [ | p args | | | | | ]; try discriminate Hok.
    destruct p as [p | p | p | p | p]; try discriminate Hok;
      destruct p; try discriminate Hok.
    destruct args as [ | [y | | ] [ | ]]; try discriminate Hok.
    lazymatch goal with
    | |- context [Prim (Unary (Block_load ?b ?m ?f)) _] =>
      rename b into bk, m into mut, f into field
    end.
    destruct (lookup y held) as [shs | ] eqn:Hy; [ | discriminate Hok ].
    apply andb_true_iff in Hok as [Hused Hshape].
    destruct (held_ok y shs Hy) as (Hyu & Hyc & _ & _).
    assert (Hyf : fresh y) by (apply Hdf; left; reflexivity).
    pose proof (named_plain_load (Block_load bk mut field) y Hyu Hyf) as Hnp.
    assert (Hxu : fields_of unboxed x = None).
    { destruct (nth _ shs None) as [r | ].
      - apply andb_true_iff in Hshape as [_ Hp].
        cbn [FlambdaReaperUnboxingRefinesSpec.plain_simple] in Hp.
        unfold FlambdaReaperUnboxingRefinesSpec.plain_variable,
          Keyed.is_bound in Hp.
        unfold fields_of. destruct (Keyed.lookup _ _ _);
          [ discriminate Hp | reflexivity ].
      - unfold plain_c in Hshape. apply andb_true_iff in Hshape as [Hp _].
        cbn [FlambdaReaperUnboxingRefinesSpec.plain_simple] in Hp.
        unfold FlambdaReaperUnboxingRefinesSpec.plain_variable,
          Keyed.is_bound in Hp.
        unfold fields_of. destruct (Keyed.lookup _ _ _);
          [ discriminate Hp | reflexivity ]. }
    change (unboxed_of_node unboxed (Node_variable x))
      with (fields_of unboxed x).
    rewrite Hxu. cbn beta iota.
    destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
    destruct (is_var_used sol x kind); [ | exact IHrv ].
    assert (Hlet : ∀ b : expr,
              rebuild_let_u sol unboxed changed (ue_env enu) x kind
                (Prim (Unary (Block_load bk mut field)) [Var y]) b
              = Let x kind
                  (rebuild_named sol (ue_env enu) x
                     (Prim (Unary (Block_load bk mut field)) [Var y])) b).
    { intros b. unfold rebuild_let_u. cbn [field_read unboxed_of changed_of].
      change (unboxed_of_node unboxed (Node_variable y))
        with (fields_of unboxed y).
      rewrite Hyu. rewrite Hyc.
      rewrite (named_plain_u sol unboxed (ue_env enu) x _ Hnp).
      reflexivity. }
    assert (Hrn : rebuild_named sol (ue_env enu) x
                    (Prim (Unary (Block_load bk mut field)) [Var y])
                  = Prim (Unary (Block_load bk mut field)) [Var y]).
    { cbn [rebuild_named map rewrite_simple]. unfold kind_of_variable.
      rewrite (ci_kinds _ _ _ Hci). unfold used_in in Hused.
      rewrite Hused. reflexivity. }
    destruct (changed_of_node changed (Node_variable x)) as [r0 | ] eqn:Hxc;
      [ unfold rebuild_changed_binding | ];
      rewrite Hlet, Hrn; intros Hho;
      (eapply rv_load_held; [ exact Hy | | exact (IHrv Hho) ]);
      destruct (nth (Z.to_nat field) shs None) as [r | ] eqn:Hn.
    + apply andb_true_iff in Hshape as [Hch _].
      apply repr_option_eqb_eq in Hch. unfold changed_name in Hch.
      rewrite (CHf_var unboxed changed x Hxf). exact Hch.
    + unfold plain_c in Hshape. apply andb_true_iff in Hshape as [_ Hnc].
      cbn [not_changed] in Hnc. unfold changed_name in Hnc.
      rewrite Hxc in Hnc. discriminate Hnc.
    + apply andb_true_iff in Hshape as [Hch _].
      apply repr_option_eqb_eq in Hch. unfold changed_name in Hch.
      rewrite Hxc in Hch. discriminate Hch.
    + apply plain_variable_M2; [ exact Hx | ].
      apply (plain_c_var_M' unboxed changed x); [ exact Hshape | exact Hxf ].
Qed.

Lemma rebuild_value_slots_vars (en : rebuild_env) (bound : list node)
    (vs : list (value_slot * simple)) :
  incl (variables_in_slots (rebuild_value_slots sol en bound vs))
    (variables_in_slots vs).
Proof.
  intros z Hz. unfold variables_in_slots, rebuild_value_slots in *.
  apply in_flat_map in Hz as (ws & Hws & Hz).
  apply in_flat_map in Hws as ([w s] & Hin & Hws).
  destruct (existsb _ bound); [ | destruct Hws ].
  destruct Hws as [<- | []]. apply in_flat_map. exists (w, s).
  split; [ exact Hin | exact (rewrite_simple_vars sol en s z Hz) ].
Qed.

Lemma slots_plain_M2 (en : rebuild_env) (bound : list node)
    (vs : list (value_slot * simple)) :
  (∀ z, z ∈ variables_in_slots vs -> lookup z held = None) ->
  forallb (fun ws => plain_simple MM (snd ws))
    (rebuild_value_slots sol en bound vs)
  = true ->
  forallb (fun ws => plain_simple M2 (snd ws))
    (rebuild_value_slots sol en bound vs)
  = true.
Proof.
  intros Hz H. rewrite forallb_forall in H |- *. intros ws Hws.
  pose proof (H ws Hws) as Hp.
  unfold rebuild_value_slots in Hws.
  apply in_flat_map in Hws as ([w s] & Hin & Hws).
  destruct (existsb _ bound); [ | destruct Hws ].
  destruct Hws as [<- | []]. cbn [snd] in Hp |- *.
  rewrite plain_simple_MH; [ exact Hp | ].
  intros z Hz'. apply Hz. unfold variables_in_slots. apply in_flat_map.
  exists (w, s).
  split; [ exact Hin | exact (rewrite_simple_vars sol en s z Hz') ].
Qed.

Lemma let_rebuilt_v (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ctx : option code_id)
    (ce : finite_map (list node)) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  cinv C en enu ->
  reprh (env_kinds en) C (Let x kind d body) = true ->
  names_ok unboxed (Let x kind d body) ->
  edges ctx ce (Let x kind d body) ->
  ∀ D : list continuation,
  (hoc (cc (bind_variables en [(x, kind)]) body) ->
   RV D (cc (bind_variables en [(x, kind)]) body)
     (uu (ubind_variables enu [(x, kind)]) body)) ->
  hoc (cc en (Let x kind d body)) ->
  RV D (cc en (Let x kind d body)) (uu enu (Let x kind d body)).
Proof.
  intros Hci Hrepr Hnames Hedges D IHrv.
  cbn [repr_expr_h] in Hrepr.
  apply andb_true_iff in Hrepr as [Hrepr _].
  apply andb_true_iff in Hrepr as [Hkind Hbind].
  destruct Hedges as [Hnamed_edges _].
  unfold names_ok in Hnames. cbn [variables_of] in Hnames.
  assert (Hxf : fresh x) by (apply Hnames; left; reflexivity).
  assert (Hdf : ∀ z, z ∈ variables_in_named d -> fresh z)
    by (intros z Hz; apply Hnames; right; apply in_or_app; left; exact Hz).
  apply orb_true_iff in Hbind as [Hbind | Hheld].
  2: { refine (held_let_rebuilt C en enu x kind d body Hci Hheld _ D IHrv).
       intros z [<- | Hz]; [ exact Hxf | exact (Hdf z Hz) ]. }
  apply andb_true_iff in Hbind as [Hnh Hbind].
  unfold no_held in Hnh. rewrite forallb_forall in Hnh.
  assert (Hxh : lookup x held = None)
    by (apply is_none_eq; apply Hnh; left; reflexivity).
  assert (Hdh : ∀ z, z ∈ variables_in_named d -> lookup z held = None)
    by (intros z Hz; apply is_none_eq; apply Hnh; right; exact Hz).
  unfold cc_rebuild, u_rebuild in *. cbn [rebuild_expr_cc rebuild_expr_u].
  unfold is_pending_projection.
  rewrite (ci_proj _ _ _ Hci), (ci_proj_u _ _ _ Hci).
  rewrite (rebuild_named_kinds sol en (ue_env enu) x d
             (eq_sym (ci_kinds _ _ _ Hci))).
  assert (Hkd : ∀ s, simple_is_dead sol (ue_env enu) s
                     = simple_is_dead sol en s)
    by (intros s; destruct s; cbn; try reflexivity;
        unfold kind_of_variable; rewrite (ci_kinds _ _ _ Hci); reflexivity).
  unfold changed_name in Hbind.
  change (unboxed_of_node unboxed (Node_variable x)) with (fields_of unboxed x).
  assert (Hun : is_unboxed_name unboxed (Node_variable x)
                = negb (is_none (fields_of unboxed x)))
    by (unfold is_unboxed_name, Keyed.is_bound, fields_of;
        destruct (Keyed.lookup _ _ _); reflexivity).
  destruct (fields_of unboxed x) as [fields | ] eqn:Hx;
    destruct (changed_of_node changed (Node_variable x)) as [r | ] eqn:Hxc;
    try discriminate Hbind.
  - (* An unboxed variable. *)
    assert (HxM : fields_of MM x = Some fields)
      by (rewrite fields_of_M', Hxc; exact Hx).
    assert (HxCH : CH x = None)
      by (rewrite (CHf_var unboxed changed x Hxf); exact Hxc).
    assert (HxF : among x (field_variables MM) = false)
      by (rewrite field_variables_M'; exact Hxf).
    assert (HxM2 : fields_of M2 x = Some fields)
      by (rewrite fields_of_MH by exact Hxh; exact HxM).
    assert (HxF2 : among x (field_variables M2) = false)
      by (rewrite field_variables_MH; exact HxF).
    apply orb_true_iff in Hbind as [Hb | Hslot].
    + apply andb_true_iff in Hb as [Hub Hnc].
      apply (strong_unboxed_binding unboxed sol _ x kind d fields Hub) in Hdf.
      rename Hdf into Hub'.
      destruct (unboxed_binding_cases sol unboxed _ x kind d fields Hub')
        as (-> & [(tag & args & -> & Hfields)
                 | [(bn & c & -> & Hc & Hfields)
                   | [(y & fields_y & -> & Hne & Hy & Hflat & Hyused)
                     | (bk & mut & i & y & fy & nested & -> & Hne & Hy & Hny
                        & Halike)]]]);
        cbn beta iota;
        (destruct (is_dead_var sol x Value) eqn:Hdead;
         [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x Value) eqn:Hused;
         [ | exact IHrv ]);
        cbn iota.
      * (* A block. *)
        cbn [rebuild_named]. simpl in Hnamed_edges.
        destruct Hnamed_edges as [_ Hnamed_edges].
        destruct (bind_block_fields_lets2 sol unboxed (ue_env enu) x tag args
                    fields)
          with (body := rebuild_expr_u true F sol cannot_change code_deps
                          pdc unit_code_ids codes unboxed ffu changed types
                          (ubind_variables enu [(x, Value)]) body)
          as (ls & Hl & Hentries).
        { intros f u Hin.
          destruct (Hfields f u Hin) as (i & a & -> & Hnth & Hkind' & Hcase).
          rewrite kinds_env_kind in Hkind'.
          destruct (field_kept F sol unboxed is_local sol_closed local_slots
                      fields_read x fields _ u a (ue_env enu) Hx Hin
                      (proj1 Hnamed_edges i a Hnth) eq_refl)
            as [Hused' Hkept].
          exists i, a. repeat split; try assumption.
          destruct a; cbn [simple_kind] in Hkind' |- *;
            [ | reflexivity | exact Hkind' ].
          unfold kind_of_variable in Hkind' |- *.
          rewrite (ci_kinds _ _ _ Hci). exact Hkind'. }
        unfold rebuild_unboxed_binding. rewrite Hl.
        intros Hho.
        apply (rv_alloc M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ fields ls); try assumption.
        -- apply alloc_entries_MH;
             [ intros z Hz; apply Hdh;
               exact (rebuild_named_vars (ue_env enu) x
                        (Prim (Variadic (Make_block (Block_kind_values tag)))
                           args) z Hz)
             | ].
           apply alloc_entries_MM; [ | exact Hentries ].
           cbn [named_simples]. apply not_changed_fields. exact Hnc.
        -- intros q0 args0 Hq0; discriminate Hq0.
        -- exact (IHrv Hho).
      * (* A boxed number. *)
        simpl in Hnamed_edges. destruct Hnamed_edges as [_ Hnamed_edges].
        unfold no_changed in Hnc. cbn [named_simples forallb] in Hnc.
        rewrite andb_true_r in Hnc.
        destruct (bind_boxed_number_lets unboxed x bn c fields
                    (rebuild_named sol (ue_env enu) x
                       (Prim (Unary (Box_number bn)) [c])) Hc)
          with (body := rebuild_expr_u true F sol cannot_change code_deps
                          pdc unit_code_ids codes unboxed ffu changed types
                          (ubind_variables enu [(x, Value)]) body)
          as (ls & Hl & Hentries).
        { intros Hne. destruct fields as [ | [f u] fields]; [ easy | ].
          destruct (Hfields f u (or_introl eq_refl)) as (v & -> & ->).
          destruct (field_kept F sol unboxed is_local sol_closed local_slots
                      fields_read x _ _ (Not_unboxed v) c (ue_env enu) Hx
                      (or_introl eq_refl) (proj1 Hnamed_edges) eq_refl)
            as [Hused' Hkept].
          cbn [rebuild_named]. unfold field_used. rewrite Hused'. simpl.
          rewrite (kept_rewrite sol _ c Hkept). reflexivity. }
        { intros f u Hin. exact (Hfields f u Hin). }
        unfold rebuild_unboxed_binding. rewrite Hl.
        intros Hho.
        apply (rv_alloc M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ fields ls); try assumption.
        -- apply alloc_entries_MH;
             [ intros z Hz; apply Hdh;
               exact (rebuild_named_vars (ue_env enu) x
                        (Prim (Unary (Box_number bn)) [c]) z Hz)
             | ].
           apply alloc_entries_MM; [ | exact Hentries ].
           cbn [rebuild_named]. destruct (field_used sol _ _); cbn;
             [ rewrite (not_changed_rewrite sol changed _ c Hnc) | ];
             reflexivity.
        -- intros q0 args0 Hq0; cbn [rebuild_named] in Hq0;
             destruct (field_used _ _ _); discriminate Hq0.
        -- exact (IHrv Hho).
      * (* An alias of an unboxed variable. *)
        cbn [rebuild_named rewrite_simple].
        unfold kind_of_variable in Hyused |- *.
        cbn [env_kinds kinds_env] in Hyused.
        rewrite (ci_kinds _ _ _ Hci), Hyused.
        unfold rebuild_unboxed_binding.
        destruct (bind_fields_pairs fields fields_y
                    (rebuild_expr_u true F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed ffu changed types
                       (ubind_variables enu [(x, Value)]) body)
                    Hflat)
          as (pairs & Hentries & Hl).
        cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hl.
        intros Hho.
        apply (rv_alias M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x y fields fields_y pairs);
          try assumption; [ | exact (IHrv Hho) ].
        rewrite fields_of_MH by (apply Hdh; left; reflexivity).
        unfold no_changed in Hnc.
        cbn [named_simples forallb not_changed] in Hnc.
        unfold changed_name in Hnc. rewrite fields_of_M'.
        destruct (changed_of_node changed (Node_variable y));
          [ cbn in Hnc; discriminate Hnc | exact Hy ].
      * (* The load of a field unboxed in turn. *)
        cbn [rebuild_named]. unfold rebuild_unboxed_binding, load_unboxed_field.
        cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hny.
        destruct (bind_fields_pairs fields nested
                    (rebuild_expr_u true F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed ffu changed types
                       (ubind_variables enu [(x, Value)]) body)
                    Halike)
          as (pairs & Hentries & Hl).
        rewrite Hl.
        intros Hho.
        apply (rv_load M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ (Field_block (Z.to_nat i) Value)
                 (rewrite_simple sol (ue_env enu) (Var y)) y fields fy nested
                 pairs); try assumption.
        -- reflexivity.
        -- simpl. destruct (is_var_used sol y _); [ left; reflexivity | ].
           right. eexists. reflexivity.
        -- rewrite fields_of_MH by (apply Hdh; left; reflexivity).
           unfold no_changed in Hnc.
           cbn [named_simples forallb not_changed] in Hnc.
           unfold changed_name in Hnc. rewrite fields_of_M'.
           destruct (changed_of_node changed (Node_variable y));
             [ cbn in Hnc; discriminate Hnc | exact Hy ].
        -- exact (keyed_lookup_in field_eqb field_eqb_decides _ _ fy Hny).
        -- exact (IHrv Hho).
    + (* The reads of the new slots of an unboxed value. *)
      unfold unboxed_slot_read_ok, slot_read_field in Hslot.
      apply andb_true_iff in Hslot as [Hk Hslot].
      apply kind_eqb_eq in Hk. subst kind.
      destruct (field_read d) as [[f arg] | ] eqn:Hfr; [ | discriminate Hslot ].
      destruct f as [ | w | | | | | | | ]; try discriminate Hslot.
      destruct arg as [y | | ]; try discriminate Hslot.
      destruct (fields_of unboxed y) eqn:Hyf; [ discriminate Hslot | ].
      unfold changed_name in Hslot.
      destruct (changed_of_node changed (Node_variable y)) as [r | ] eqn:Hyc;
        [ | discriminate Hslot ].
      destruct (Keyed.lookup field_eqb (Field_value_slot w) (cr_fields r))
        as [[sl | nested] | ] eqn:Hl; try discriminate Hslot.
      cbn [option_map] in Hslot.
      apply andb_true_iff in Hslot as [Hne Halike].
      unfold fields_alike in Halike.
      destruct (unboxed_field_pairs Value (Unboxed fields) (Unboxed nested))
        as [pairs | ] eqn:Hp; [ | discriminate Halike ].
      assert (Hyfr : fresh y)
        by (apply Hdf; destruct (field_read_slot d w (Var y) Hfr)
              as [-> | (fs & ->)]; left; reflexivity).
      destruct (field_read_slot d w (Var y) Hfr) as [-> | (fs & ->)];
        cbn beta iota;
        (destruct (is_dead_var sol x Value); [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x Value); [ | exact IHrv ]);
        cbn iota; unfold rebuild_unboxed_binding, load_unboxed_field;
        cbn [unboxed_of changed_of];
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y);
        rewrite Hyf, Hyc, Hl, Hp;
        intros Hho;
        (eapply rv_proj_unboxed; [ exact HxM2 | exact HxCH | exact Hxh
                                 | exact HxF2 | reflexivity | | | | exact Hp
                                 | exact (IHrv Hho) ]);
        [ cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl)
        | cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl) ].
  - (* A changed variable: a set whose representation changes. *)
    destruct d as [ | | | slot decls vs | | | ]; try discriminate Hbind.
    unfold changed_set_ok in Hbind.
    apply andb_true_iff in Hbind as [Hbind Hfields].
    apply andb_true_iff in Hbind as [Hbind Hdist].
    apply andb_true_iff in Hbind as [Hbind Hproj].
    apply andb_true_iff in Hbind as [Hbind Hlk].
    apply andb_true_iff in Hbind as [Hk Hslot].
    apply kind_eqb_eq in Hk. subst kind.
    apply Pos.eqb_eq in Hslot. subst slot.
    apply option_code_eqb_eq in Hlk.
    destruct (projections_of_set x (Closure_of_set (cr_current r) decls vs)
                body)
      eqn:Hp; [ | discriminate Hproj ].
    cbn [existsb orb]. rewrite Hun. cbn [is_none negb orb].
    destruct (is_dead_var sol x Value); [ intros _; apply rv_invalid | ].
    destruct (is_var_used sol x Value); [ | exact IHrv ].
    unfold rebuild_set_u. rewrite Hxc. cbn [rebuild_set].
    change (rename_function_slot r (cr_current r)) with (current_slot r).
    assert (Hvz : ∀ z, z ∈ variables_in_slots vs -> fresh z)
      by (intros z Hz; apply Hdf; exact Hz).
    destruct (changed_slots F sol unboxed changed en (ue_env enu) x r vs
                Hfields Hvz)
      as [Heq Hok].
    rewrite Heq.
    assert (Hvsh : oks (fun z => lookup z held = None)
                     (variables_in_slots
                        (rebuild_value_slots sol en
                           (set_closure_nodes F (Node_variable x)) vs)))
      by (intros z Hz; apply Hdh; exact (rebuild_value_slots_vars _ _ _ z Hz)).
    intros Hho.
    rewrite <- (new_slots_MH MM held r _ Hvsh).
    apply rv_set.
    + rewrite (CHf_var unboxed changed x Hxf). exact Hxc.
    + exact Hlk.
    + exact (set_fields_MH MM CH held r _ Hvsh Hok).
    + rewrite (new_slots_MH MM held r _ Hvsh).
      unfold new_slots. rewrite (new_slots_keys unboxed changed _ _ Hok).
      apply distinct_NoDup. exact Hdist.
    + exact (IHrv Hho).
  - (* A plain variable. *)
    assert (Hplainx : plain_variable MM x = true).
    { rewrite plain_variable_M', Hxc, andb_true_r. unfold plain_variable.
      rewrite Hxf. unfold Keyed.is_bound. unfold fields_of in Hx.
      rewrite Hx. reflexivity. }
    assert (Hplainx2 : plain_variable M2 x = true)
      by exact (plain_variable_M2 x Hxh Hplainx).
    apply orb_true_iff in Hbind as [Hbind | Hslot];
      [ apply orb_true_iff in Hbind as [Hb | Hset] | ].
    + (* A simple, a primitive, or a read of an unboxed name. *)
      apply andb_true_iff in Hb as [Hpb Hnc].
      pose proof (strong_plain_binding unboxed x kind d Hpb Hdf) as Hpb'.
      destruct (plain_binding_cases sol unboxed x kind d Hpb')
        as [Hnp | (p & y & f & fs & -> & Hread & Hreads & Hnamed & Hy
                   & Hkindc)].
      * destruct d as [s | p args | | | | | ];
          try (cbn in Hnp; discriminate Hnp);
          cbn beta iota;
          (destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ]);
          (destruct (is_var_used sol x kind); [ | exact IHrv ]);
          cbn iota;
          rewrite (rebuild_let_u_plain_c sol unboxed changed (ue_env enu) x
                     kind _ _ Hnp Hnc);
          intros Hho;
          (apply rv_let; [ exact Hplainx2 | | | exact (IHrv Hho) ]);
          try (rewrite named_plain_MH;
               [ apply named_plain_rebuilt;
                 exact (named_plain_MM unboxed changed _ Hnp Hnc)
               | intros z Hz; apply Hdh;
                 exact (rebuild_named_vars _ x _ z Hz) ]);
          apply rebuild_named_not_heap;
          eapply FlambdaReaperFlowProofs.named_edges_not_heap;
          exact Hnamed_edges.
      * cbn beta iota.
        destruct (is_dead_var sol x kind) eqn:Hdead;
          [ intros _; apply rv_invalid | ].
        destruct (is_var_used sol x kind) eqn:Hused; [ | exact IHrv ].
        cbn iota. rewrite (Hnamed (ue_env enu)).
        assert (Hacc : g_accessor (graph_of_facts F) (Node_variable x) f
                         (Node_variable y)).
        { clear -Hread Hnamed_edges.
          destruct p; try discriminate Hread; simpl in Hread;
            injection Hread as <-; exact (proj1 (proj2 Hnamed_edges)). }
        destruct (reads_found x y kind f fs Hx Hy Hacc
                    (read_block_like p y f Hread) Hdead Hused Hkindc)
          as (v & Hv).
        unfold rebuild_let_u.
        assert (Hfr : field_read (Prim (Unary p) [Var y]) = Some (f, Var y))
          by (clear -Hread; destruct p; try discriminate Hread; exact Hread).
        rewrite Hfr. cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hv.
        intros Hho.
        apply (rv_read M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x kind
                 (Prim (Unary p) [rewrite_simple sol (ue_env enu) (Var y)]) f
                 (rewrite_simple sol (ue_env enu) (Var y)) y v fs).
        -- exact Hplainx2.
        -- apply Hreads.
        -- simpl. destruct (is_var_used sol y _); [ left; reflexivity | ].
           right. eexists. reflexivity.
        -- rewrite fields_of_MH by (apply Hdh; left; reflexivity).
           rewrite fields_of_M'. unfold no_changed in Hnc.
           cbn [named_simples forallb not_changed] in Hnc.
           unfold changed_name in Hnc.
           destruct (changed_of_node changed (Node_variable y));
             [ cbn in Hnc; discriminate Hnc | exact Hy ].
        -- exact (keyed_lookup_in field_eqb field_eqb_decides f _ fs Hv).
        -- exact (IHrv Hho).
    + (* A set of closures that does not change. *)
      destruct d as [ | | | slot decls vs | | | ]; try discriminate Hset.
      unfold plain_set_ok in Hset. apply andb_true_iff in Hset as [Hvs Hproj].
      destruct (projections_of_set x (Closure_of_set slot decls vs) body)
        eqn:Hp; [ | discriminate Hproj ].
      cbn [existsb orb]. rewrite Hun. cbn [is_none negb orb].
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind); [ | exact IHrv ].
      unfold rebuild_set_u. rewrite Hxc. cbn [rebuild_set].
      destruct (rebuild_value_slots_c sol unboxed changed en (ue_env enu)
                  (set_closure_nodes F (Node_variable x)) vs
                  (eq_sym (ci_kinds _ _ _ Hci)) Hvs Hdf)
        as [Heq Hplain].
      rewrite Heq. intros Hho.
      apply rv_plain_set; [ exact Hplainx2 | | exact (IHrv Hho) ].
      apply slots_plain_M2; [ | exact Hplain ].
      intros z Hz. apply Hdh. exact Hz.
    + (* A read of a new slot. *)
      unfold plain_slot_read_ok, slot_read_field in Hslot.
      destruct (field_read d) as [[f arg] | ] eqn:Hfr; [ | discriminate Hslot ].
      destruct f as [ | w | | | | | | | ]; try discriminate Hslot.
      destruct arg as [y | | ]; try discriminate Hslot.
      destruct (fields_of unboxed y) eqn:Hyf; [ discriminate Hslot | ].
      unfold changed_name in Hslot.
      destruct (changed_of_node changed (Node_variable y)) as [r | ] eqn:Hyc;
        [ | discriminate Hslot ].
      destruct (Keyed.lookup field_eqb (Field_value_slot w) (cr_fields r))
        as [[sl | nested] | ] eqn:Hl; try discriminate Hslot.
      assert (Hyfr : fresh y)
        by (apply Hdf; destruct (field_read_slot d w (Var y) Hfr)
              as [-> | (fs & ->)]; left; reflexivity).
      destruct (field_read_slot d w (Var y) Hfr) as [-> | (fs & ->)];
        cbn beta iota;
        (destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x kind); [ | exact IHrv ]);
        cbn iota; unfold rebuild_let_u; rewrite Hfr;
        cbn [unboxed_of changed_of];
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y);
        rewrite Hyf, Hyc, Hl;
        intros Hho;
        (eapply rv_proj; [ exact Hplainx2 | reflexivity | | | |
                           exact (IHrv Hho) ]);
        [ cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl)
        | cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl) ].
Qed.


(* ------------------------------------------------------------------------ *)
(* The names of the first rebuild                                           *)
(* ------------------------------------------------------------------------ *)

(* The first rebuild of a term has the variables of the term and names of
   wrappers from [ff], and the continuations of the term and [ff]. *)
Definition names_below (e e' : expr) : Prop :=
  (∀ z, z ∈ variables_of e' -> z ∈ variables_of e ∨ (ff <= z)%positive)
  ∧ (∀ k, k ∈ continuations_of e' -> k ∈ continuations_of e ∨ k = ff).

Lemma rebuild_set_vars (en : rebuild_env) (bound : list node) (d : named) :
  incl (variables_in_named (rebuild_set sol en bound d))
    (variables_in_named d).
Proof.
  intros z Hz. destruct d; cbn [rebuild_set variables_in_named] in Hz |- *;
    try exact Hz; exact (rebuild_value_slots_vars en bound _ z Hz).
Qed.

Lemma rebuild_static_const_vars (en : rebuild_env) (s : symbol)
    (c : static_const) :
  incl (variables_in_static_const (rebuild_static_const sol en s c))
    (variables_in_static_const c).
Proof.
  intros z Hz.
  destruct c; cbn [rebuild_static_const variables_in_static_const] in Hz |- *;
    try exact Hz;
    first
      [ exact (rebuild_value_slots_vars en _ _ z Hz)
      | exact (rebuild_fields_vars en _ _ 0 z Hz)
      | exact (rewrite_simples_vars sol en _ z Hz)
      | match type of Hz with
        | context [rewrite_or_variable _ _ ?a] =>
          destruct a as [x | | ]; cbn [rewrite_or_variable] in Hz;
          [ destruct (is_var_used sol x _); [ exact Hz | destruct Hz ]
          | exact Hz | exact Hz ]
        end ].
Qed.

Lemma rewrite_apply_cont_names (en : rebuild_env) (ac ac' : apply_cont) :
  rewrite_apply_cont sol en ac = Some ac' ->
  incl (variables_in_apply_cont ac') (variables_in_apply_cont ac)
  ∧ apply_cont_continuations ac' = apply_cont_continuations ac.
Proof.
  unfold rewrite_apply_cont. destruct (existsb _ _); [ discriminate | ].
  intros H. injection H as <-. split; [ | reflexivity ].
  unfold variables_in_apply_cont. cbn [ac_args]. intros z Hz.
  apply (rewrite_simples_vars sol en (ac_args ac)).
  destruct (lookup _ _) as [mask | ]; [ | exact Hz ].
  exact (vars_simples_incl _ _ (filter_kept_incl _ _) z Hz).
Qed.

Lemma binding_names_gen (en : rebuild_env) (b : static_binding) :
  (∀ (id : code_id) (c : code), b = Bind_code id c ->
     ∀ en' : rebuild_env, names_below (code_body c) (cc en' (code_body c))) ->
  (∀ z, z ∈ flat_map variables_in_binding
              (rebuild_binding_cc F sol cannot_change code_deps
                 pdc unit_code_ids codes ff types en b) ->
        z ∈ variables_in_binding b ∨ (ff <= z)%positive)
  ∧ (∀ k, k ∈ flat_map continuations_in_binding
                (rebuild_binding_cc F sol cannot_change code_deps
                   pdc unit_code_ids codes ff types en b) ->
          k ∈ continuations_in_binding b ∨ k = ff).
Proof.
  intros IHb.
  destruct b as [id c | id | s c]; cbn [rebuild_binding_cc].
  - destruct (is_code_id_used sol id);
      [ | split; intros ? Hz; cbn in Hz; destruct Hz ].
    destruct c as [params mc ret exn md cbody].
    pose proof (IHb id (Code params mc ret exn md cbody) eq_refl) as IHc.
    cbn [code_body] in IHc. cbn [rebuild_code_cc].
    repeat match goal with
           | |- context [match ?t with
                         | Not_changing_calling_convention => _
                         | Changing_calling_convention _ _ => _ end] =>
             destruct t
           end;
      (split;
       [ intros z Hz; cbn [flat_map variables_in_binding
                            variables_in_code app] in Hz |- *;
         rewrite app_nil_r in Hz;
         destruct Hz as [<- | Hz]; [ left; left; reflexivity | ];
         apply in_app_or in Hz as [Hz | Hz];
         [ left; right; apply in_or_app; left;
           try exact (filter_kept_incl _ _ z Hz); exact Hz | ];
         destruct (existsb _ _);
         [ destruct Hz
         | destruct (proj1 (IHc _) z Hz) as [H | H];
           [ left; right; apply in_or_app; right; exact H
           | right; exact H ] ]
       | intros k Hk'; cbn [flat_map continuations_in_binding
                             continuations_in_code app] in Hk' |- *;
         rewrite app_nil_r in Hk';
         destruct Hk' as [<- | [<- | Hk']];
         [ left; left; reflexivity | left; right; left; reflexivity | ];
         destruct (existsb _ _);
         [ destruct Hk'
         | destruct (proj2 (IHc _) k Hk') as [H | H];
           [ left; right; right; exact H | right; exact H ] ] ]).
  - split; intros ? Hz; cbn in Hz; destruct Hz.
  - destruct (static_const_is_used sol s c);
      [ | split; intros ? Hz; destruct Hz ].
    split; intros ? Hz; cbn [flat_map variables_in_binding
                               continuations_in_binding app] in Hz |- *;
      try rewrite app_nil_r in Hz; [ left | destruct Hz ].
    exact (rebuild_static_const_vars en s c _ Hz).
Qed.


Lemma cc_names :
  (∀ (e : expr) (en : rebuild_env), names_below e (cc en e))
  ∧ (∀ (h : continuation_handler) (en : rebuild_env) (dc : bool)
       (mask : list bool),
       (∀ z, z ∈ variables_in_handler
                   (rebuild_handler_cc F sol cannot_change code_deps pdc
                      unit_code_ids codes ff types en dc mask h) ->
             z ∈ variables_in_handler h ∨ (ff <= z)%positive)
       ∧ (∀ k, k ∈ continuations_in_handler
                     (rebuild_handler_cc F sol cannot_change code_deps pdc
                        unit_code_ids codes ff types en dc mask h) ->
               k ∈ continuations_in_handler h ∨ k = ff)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH en.
    assert (Hlet : ∀ (en' : rebuild_env) (d' : named),
              incl (variables_in_named d') (variables_in_named d) ->
              names_below (Let x kind d body)
                (Let x kind d' (cc en' body))).
    { intros en' d' Hd. destruct (IH en') as [Hv Hk]. split.
      - intros z [<- | Hz]; [ left; left; reflexivity | ].
        apply in_app_or in Hz as [Hz | Hz].
        + left. right. apply in_or_app. left. exact (Hd z Hz).
        + destruct (Hv z Hz) as [H | H];
            [ left; right; apply in_or_app; right; exact H | right; exact H ].
      - intros k Hk'. exact (Hk k Hk'). }
    assert (Hbody : ∀ en' : rebuild_env,
              names_below (Let x kind d body) (cc en' body)).
    { intros en'. destruct (IH en') as [Hv Hk]. split.
      - intros z Hz. destruct (Hv z Hz) as [H | H];
          [ left; right; apply in_or_app; right; exact H | right; exact H ].
      - intros k Hk'. exact (Hk k Hk'). }
    assert (Hinv : names_below (Let x kind d body) Invalid)
      by (split; intros ? []).
    unfold cc_rebuild. cbn [rebuild_expr_cc].
    destruct (is_pending_projection en x d);
      [ exact (Hlet _ d (fun z Hz => Hz)) | ].
    destruct d; cbn beta iota;
      repeat match goal with
             | |- context [if ?b then _ else _] => destruct b
             end;
      first
        [ exact Hinv
        | exact (Hbody _)
        | apply Hlet;
          first [ apply rebuild_named_vars | apply rebuild_set_vars ] ].
  - (* Let_static *)
    intros bindings body IHcode IH en.
    unfold cc_rebuild. cbn [rebuild_expr_cc].
    destruct (IH (bind_variables en [])) as [Hv Hk].
    assert (Hb : ∀ b : static_binding, b ∈ bindings ->
              (∀ z, z ∈ flat_map variables_in_binding
                          (rebuild_binding_cc F sol cannot_change code_deps
                             pdc unit_code_ids codes ff types en b) ->
                    z ∈ variables_in_binding b ∨ (ff <= z)%positive)
              ∧ (∀ k, k ∈ flat_map continuations_in_binding
                            (rebuild_binding_cc F sol cannot_change code_deps
                               pdc unit_code_ids codes ff types en b) ->
                      k ∈ continuations_in_binding b ∨ k = ff)).
    { intros b Hin. apply binding_names_gen.
      intros id c -> en'. exact (IHcode id c Hin en'). }
    split.
    + intros z Hz. cbn [variables_of] in Hz |- *.
      apply in_app_or in Hz as [Hz | Hz].
      * apply in_flat_map in Hz as (b' & Hb' & Hz).
        apply in_flat_map in Hb' as (b & Hin & Hb').
        assert (Hz' : z ∈ flat_map variables_in_binding
                            (rebuild_binding_cc F sol cannot_change code_deps
                               pdc unit_code_ids codes ff types en b))
          by (apply in_flat_map; exists b'; split; assumption).
        destruct (proj1 (Hb b Hin) z Hz') as [H | H]; [ left | right; exact H ].
        apply in_or_app. left. apply in_flat_map. exists b. split; assumption.
      * destruct (Hv z Hz) as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
    + intros k Hk'. cbn [continuations_of] in Hk' |- *.
      apply in_app_or in Hk' as [Hk' | Hk'].
      * apply in_flat_map in Hk' as (b' & Hb' & Hk').
        apply in_flat_map in Hb' as (b & Hin & Hb').
        assert (Hk'' : k ∈ flat_map continuations_in_binding
                             (rebuild_binding_cc F sol cannot_change code_deps
                                pdc unit_code_ids codes ff types en b))
          by (apply in_flat_map; exists b'; split; assumption).
        destruct (proj2 (Hb b Hin) k Hk'') as [H | H];
          [ left | right; exact H ].
        apply in_or_app. left. apply in_flat_map. exists b. split; assumption.
      * destruct (Hk k Hk') as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH en. unfold cc_rebuild. cbn [rebuild_expr_cc].
    cbv zeta.
    destruct (IH (bind_continuations en
                    [(k, handler_mask sol (handler_is_exn_handler h) h)]))
      as [Hv Hk].
    destruct (among k _); cbn [variables_of continuations_of]; split.
    + intros z Hz. apply in_app_or in Hz as [Hz | Hz].
      * destruct (proj1 (IHh en true _) z Hz) as [H | H];
          [ left; apply in_or_app; left; exact H | right; exact H ].
      * destruct (Hv z Hz) as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
    + intros k0 [<- | Hk0]; [ left; left; reflexivity | ].
      apply in_app_or in Hk0 as [Hk0 | Hk0].
      * destruct (proj2 (IHh en true _) k0 Hk0) as [H | H];
          [ left; right; apply in_or_app; left; exact H | right; exact H ].
      * destruct (Hk k0 Hk0) as [H | H];
          [ left; right; apply in_or_app; right; exact H | right; exact H ].
    + intros z Hz. destruct (Hv z Hz) as [H | H];
        [ left; apply in_or_app; right; exact H | right; exact H ].
    + intros k0 Hk0. destruct (Hk k0 Hk0) as [H | H];
        [ left; right; apply in_or_app; right; exact H | right; exact H ].
  - (* Let_cont_recursive *)
    intros handlers body IHh IH en. unfold cc_rebuild. cbn [rebuild_expr_cc].
    cbv zeta.
    set (en' := bind_continuations en
                  (map (fun '(k, h) => (k, handler_mask sol false h))
                     handlers)).
    destruct (IH en') as [Hv Hk].
    cbn [variables_of continuations_of]. split.
    + intros z Hz. apply in_app_or in Hz as [Hz | Hz].
      * apply in_flat_map in Hz as (kh & Hkh & Hz).
        apply in_map_iff in Hkh as ([k h] & <- & Hin).
        cbn [snd] in Hz.
        destruct (proj1 (IHh k h Hin en' false _) z Hz) as [H | H];
          [ left | right; exact H ].
        apply in_or_app. left. apply in_flat_map. exists (k, h).
        split; [ exact Hin | exact H ].
      * destruct (Hv z Hz) as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
    + intros k0 Hk0. apply in_app_or in Hk0 as [Hk0 | Hk0].
      * apply in_flat_map in Hk0 as (kh & Hkh & Hk0).
        apply in_map_iff in Hkh as ([k h] & <- & Hin).
        cbn [fst snd] in Hk0. destruct Hk0 as [<- | Hk0].
        -- left. apply in_or_app. left. apply in_flat_map. exists (k, h).
           split; [ exact Hin | left; reflexivity ].
        -- destruct (proj2 (IHh k h Hin en' false _) k0 Hk0) as [H | H];
             [ left | right; exact H ].
           apply in_or_app. left. apply in_flat_map. exists (k, h).
           split; [ exact Hin | right; exact H ].
      * destruct (Hk k0 Hk0) as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
  - (* Apply *)
    intros ap en. unfold cc_rebuild. cbn [rebuild_expr_cc].
    destruct (rebuild_apply_cc_names F sol cannot_change code_deps pdc
                unit_code_ids codes ff types en ap) as [Hv Hk].
    split; [ exact Hv | ].
    intros k Hk'. destruct (Hk k Hk') as [-> | [-> | ->]];
      [ left; left; reflexivity | left; right; left; reflexivity
      | right; reflexivity ].
  - (* Apply_cont *)
    intros ac en. unfold cc_rebuild. cbn [rebuild_expr_cc].
    unfold rebuild_apply_cont.
    destruct (rewrite_apply_cont sol en ac) as [ac' | ] eqn:Hac;
      [ | split; intros ? [] ].
    destruct (rewrite_apply_cont_names en ac ac' Hac) as [Hv Hk].
    split.
    + intros z Hz. left. exact (Hv z Hz).
    + intros k Hk'. left. change (k ∈ apply_cont_continuations ac).
      rewrite <- Hk. exact Hk'.
  - (* Switch *)
    intros scrutinee arms en. unfold cc_rebuild. cbn [rebuild_expr_cc].
    unfold rebuild_switch.
    destruct (Keyed.is_empty _); [ split; intros ? [] | ].
    assert (Harm : ∀ d ac', (d, ac') ∈
                     flat_map (fun '(d, ac) =>
                                 match rewrite_apply_cont sol en ac with
                                 | Some ac => [(d, ac)]
                                 | None => []
                                 end) (Keyed.compact Z.eqb arms) ->
              ∃ ac, (d, ac) ∈ arms
                    ∧ incl (variables_in_apply_cont ac')
                        (variables_in_apply_cont ac)
                    ∧ apply_cont_continuations ac'
                      = apply_cont_continuations ac).
    { intros d ac' H. apply in_flat_map in H as ([d0 ac0] & H0 & H).
      destruct (rewrite_apply_cont sol en ac0) as [ac1 | ] eqn:Hr;
        [ | destruct H ].
      destruct H as [Heq | []]. injection Heq as <- <-.
      exists ac0. split.
      - apply (keyed_in_compact Z.eqb
                 (fun a b => conj (proj1 (Z.eqb_eq a b))
                                (proj2 (Z.eqb_eq a b))))
          in H0.
        exact (keyed_lookup_in Z.eqb
                 (fun a b => conj (proj1 (Z.eqb_eq a b))
                                (proj2 (Z.eqb_eq a b))) _ _ _ H0).
      - exact (rewrite_apply_cont_names en ac0 ac1 Hr). }
    cbn [variables_of continuations_of]. split.
    + intros z Hz. left. apply in_app_or in Hz as [Hz | Hz].
      * apply in_or_app. left. exact (rewrite_simple_vars sol en _ z Hz).
      * apply in_or_app. right.
        apply in_flat_map in Hz as ([d ac'] & Hin & Hz).
        destruct (Harm d ac' Hin) as (ac & Hac & Hv & _).
        apply in_flat_map. exists (d, ac). split; [ exact Hac | ].
        exact (Hv z Hz).
    + intros k Hk'. left. apply in_flat_map in Hk' as ([d ac'] & Hin & Hk').
      destruct (Harm d ac' Hin) as (ac & Hac & _ & Hk).
      apply in_flat_map. exists (d, ac). split; [ exact Hac | ].
      cbn [snd] in Hk' |- *. rewrite <- Hk. exact Hk'.
  - (* Invalid *)
    intros en. split; intros ? [].
  - (* Handler *)
    intros params md handler IH en dc mask.
    cbn [rebuild_handler_cc variables_in_handler continuations_in_handler].
    destruct (dc && _).
    + split; [ | intros ? [] ].
      intros z Hz. rewrite app_nil_r in Hz. left. apply in_or_app. left.
      exact (filter_kept_incl _ _ z Hz).
    + destruct (IH (bind_variables en (with_kinds params
                                         (hm_params_kinds md))))
        as [Hv Hk].
      split; [ | exact Hk ].
      intros z Hz. apply in_app_or in Hz as [Hz | Hz].
      * left. apply in_or_app. left. exact (filter_kept_incl _ _ z Hz).
      * destruct (Hv z Hz) as [H | H];
          [ left; apply in_or_app; right; exact H | right; exact H ].
Qed.

Lemma binding_names (en : rebuild_env) (b : static_binding) :
  (∀ z, z ∈ flat_map variables_in_binding
              (rebuild_binding_cc F sol cannot_change code_deps
                 pdc unit_code_ids codes ff types en b) ->
        z ∈ variables_in_binding b ∨ (ff <= z)%positive)
  ∧ (∀ k, k ∈ flat_map continuations_in_binding
                (rebuild_binding_cc F sol cannot_change code_deps
                   pdc unit_code_ids codes ff types en b) ->
          k ∈ continuations_in_binding b ∨ k = ff).
Proof.
  apply binding_names_gen. intros id c _ en'. exact (proj1 cc_names _ en').
Qed.

(* The fragment holds no carrier and no continuation of [held_conts] in the
   code of the term, and nor does its first rebuild. *)
Lemma reprh_hoc :
  (∀ (e : expr) (kinds : finite_map flambda_kind)
     (C : finite_map (list decision * bool)),
     reprh kinds C e = true -> held_out_of_code held held_conts e = true)
  ∧ (∀ (h : continuation_handler) (kinds : finite_map flambda_kind)
       (C : finite_map (list decision * bool)) (k : continuation)
       (ds : list decision),
       repr_handler_h F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp held held_conts kinds C k ds
         h
       = true ->
       held_out_of_code_h held held_conts h = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH kinds C H. cbn [repr_expr_h] in H.
    apply andb_true_iff in H as [_ H]. exact (IH _ _ H).
  - intros bindings body _ IH kinds C H. cbn [repr_expr_h] in H.
    apply andb_true_iff in H as [H Hb]. apply andb_true_iff in H as [H Hk].
    apply andb_true_iff in H as [_ Hv].
    cbn [held_out_of_code]. rewrite Hv, Hk. exact (IH _ _ Hb).
  - intros k h body IHh IH kinds C H. cbn [repr_expr_h] in H. cbv zeta in H.
    apply andb_true_iff in H as [Hh Hb]. cbn [held_out_of_code].
    apply andb_true_iff. split; [ exact (IHh _ _ _ _ Hh) | exact (IH _ _ Hb) ].
  - intros handlers body IHh IH kinds C H. cbn [repr_expr_h] in H.
    cbv zeta in H. apply andb_true_iff in H as [Hh Hb].
    cbn [held_out_of_code]. apply andb_true_iff. split; [ | exact (IH _ _ Hb) ].
    apply forallb_forall. rewrite forallb_forall in Hh. intros [k h] Hin.
    exact (IHh k h Hin _ _ _ _ (Hh _ Hin)).
  - intros. reflexivity.
  - intros. reflexivity.
  - intros. reflexivity.
  - intros. reflexivity.
  - intros params md handler IH kinds C k ds H. cbn [repr_handler_h] in H.
    apply andb_true_iff in H as [_ H]. exact (IH _ _ H).
Qed.

Lemma oks_rebuilt_bindings (en : rebuild_env)
    (bindings : list static_binding) :
  no_held held (flat_map variables_in_binding bindings) = true ->
  ∀ z : variable,
    z ∈ flat_map variables_in_binding
          (flat_map
             (rebuild_binding_cc F sol cannot_change code_deps pdc
                unit_code_ids codes ff types en)
             bindings) ->
    lookup z held = None.
Proof.
  intros Hv z Hz. apply in_flat_map in Hz as (b' & Hb' & Hz).
  apply in_flat_map in Hb' as (b & Hin & Hb').
  assert (Hz' : z ∈ flat_map variables_in_binding
                      (rebuild_binding_cc F sol cannot_change code_deps
                         pdc unit_code_ids codes ff types en b))
    by (apply in_flat_map; exists b'; split; assumption).
  destruct (proj1 (binding_names en b) z Hz') as [H | H].
  - unfold no_held in Hv. rewrite forallb_forall in Hv.
    apply is_none_eq. apply Hv. apply in_flat_map. exists b.
    split; assumption.
  - destruct (lookup z held) as [shs | ] eqn:E; [ | reflexivity ].
    destruct (held_ok z shs E) as (_ & _ & _ & Hlt). lia.
Qed.

Lemma conts_rebuilt_bindings (en : rebuild_env)
    (bindings : list static_binding) :
  forallb (not_held_cont held_conts)
    (flat_map continuations_in_binding bindings)
  = true ->
  forallb (not_held_cont held_conts)
    (flat_map continuations_in_binding
       (flat_map
          (rebuild_binding_cc F sol cannot_change code_deps pdc
             unit_code_ids codes ff types en)
          bindings))
  = true.
Proof.
  intros Hk. rewrite forallb_forall in Hk |- *. intros k Hin.
  apply in_flat_map in Hin as (b' & Hb' & Hin).
  apply in_flat_map in Hb' as (b & Hb & Hb').
  assert (Hin' : k ∈ flat_map continuations_in_binding
                       (rebuild_binding_cc F sol cannot_change code_deps
                          pdc unit_code_ids codes ff types en b))
    by (apply in_flat_map; exists b'; split; assumption).
  destruct (proj2 (binding_names en b) k Hin') as [H | ->].
  - apply Hk. apply in_flat_map. exists b. split; assumption.
  - unfold not_held_cont. apply negb_true_iff.
    destruct (among ff (map fst held_conts)) eqn:E; [ | reflexivity ].
    apply among_In in E. exfalso. exact (held_conts_ff ff E eq_refl).
Qed.

Lemma hoc_apply (en : rebuild_env) (ap : apply_expr) :
  hoc (cc en (Apply ap)).
Proof.
  unfold cc_rebuild. cbn [rebuild_expr_cc]. unfold rebuild_apply_cc.
  destruct (apply_calling_convention_change _ _ _ _ _ _ ap).
  - unfold rebuild_apply. destruct (_ || _); [ reflexivity | ].
    unfold make_apply_wrapper. destruct (lookup _ _);
      [ destruct (forallb _ _) | ]; reflexivity.
  - destruct (_ || _); [ reflexivity | ].
    unfold make_apply_wrapper_cc. destruct (forallb _ _); reflexivity.
Qed.

Lemma hoc_preserved :
  (∀ (e : expr) (en : rebuild_env),
     held_out_of_code held held_conts e = true -> hoc (cc en e))
  ∧ (∀ (h : continuation_handler) (en : rebuild_env) (dc : bool)
       (mask : list bool),
       held_out_of_code_h held held_conts h = true ->
       held_out_of_code_h held held_conts
         (rebuild_handler_cc F sol cannot_change code_deps pdc unit_code_ids
            codes ff types en dc mask h)
       = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH en H. cbn [held_out_of_code] in H.
    unfold cc_rebuild. cbn [rebuild_expr_cc].
    destruct (is_pending_projection en x d); [ exact (IH _ H) | ].
    destruct d; cbn beta iota;
      repeat match goal with
             | |- context [if ?b then _ else _] => destruct b
             end;
      first [ reflexivity | exact (IH _ H) ].
  - intros bindings body _ IH en H. cbn [held_out_of_code] in H.
    apply andb_true_iff in H as [H Hb]. apply andb_true_iff in H as [Hv Hk].
    unfold cc_rebuild. cbn [rebuild_expr_cc held_out_of_code].
    apply andb_true_iff. split; [ apply andb_true_iff; split | ].
    + unfold no_held. apply forallb_forall. intros z Hz.
      rewrite (oks_rebuilt_bindings en bindings Hv z Hz). reflexivity.
    + exact (conts_rebuilt_bindings en bindings Hk).
    + exact (IH _ Hb).
  - intros k h body IHh IH en H. cbn [held_out_of_code] in H.
    apply andb_true_iff in H as [Hh Hb].
    unfold cc_rebuild. cbn [rebuild_expr_cc]. cbv zeta.
    destruct (among k _); [ | exact (IH _ Hb) ].
    cbn [held_out_of_code]. apply andb_true_iff.
    split; [ exact (IHh _ _ _ Hh) | exact (IH _ Hb) ].
  - intros handlers body IHh IH en H. cbn [held_out_of_code] in H.
    apply andb_true_iff in H as [Hh Hb].
    unfold cc_rebuild. cbn [rebuild_expr_cc held_out_of_code]. cbv zeta.
    apply andb_true_iff. split; [ | exact (IH _ Hb) ].
    apply forallb_forall. rewrite forallb_forall in Hh. intros kh Hin.
    apply in_map_iff in Hin as ([k h] & <- & Hin). cbn [snd].
    exact (IHh k h Hin _ _ _ (Hh (k, h) Hin)).
  - intros ap en _. exact (hoc_apply en ap).
  - intros ac en _. unfold cc_rebuild. cbn [rebuild_expr_cc].
    unfold rebuild_apply_cont. destruct (rewrite_apply_cont _ _ _);
      reflexivity.
  - intros scrutinee arms en _. unfold cc_rebuild. cbn [rebuild_expr_cc].
    unfold rebuild_switch. destruct (Keyed.is_empty _); reflexivity.
  - intros en _. reflexivity.
  - intros params md handler IH en dc mask H.
    cbn [held_out_of_code_h] in H.
    cbn [rebuild_handler_cc held_out_of_code_h].
    destruct (dc && _); [ reflexivity | exact (IH _ H) ].
Qed.

(* ------------------------------------------------------------------------ *)
(* The rebuilt terms                                                        *)
(* ------------------------------------------------------------------------ *)

(* The calls of the fragment are rebuilt into calls related by [rr]. *)
Hypothesis callp_rebuilt : ∀ (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ap : apply_expr)
    (D : list continuation),
  cinv C en enu -> callp C ap = true ->
  (∀ z, z ∈ variables_in_apply ap -> fresh z) ->
  ap_exn_continuation ap <> ff -> ap_exn_continuation ap <> ffu ->
  dead_in D (live (Apply ap)) ->
  rr MM CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) D (cc en (Apply ap))
    (uu enu (Apply ap)).

Lemma hoc_if (b : bool) (k : continuation) (h : continuation_handler)
    (e : expr) :
  hoc (if b then Let_cont_non_recursive k h e else e) ->
  hoc e ∧ (b = true -> held_out_of_code_h held held_conts h = true).
Proof.
  destruct b; cbn [held_out_of_code]; intros H.
  - apply andb_true_iff in H as [H1 H2].
    split; [ exact H2 | intros _; exact H1 ].
  - split; [ exact H | discriminate ].
Qed.

Lemma not_held_cont_out (k : continuation) :
  not_held_cont held_conts k = true -> k ∉ DK.
Proof.
  unfold not_held_cont. intros H Hin. apply among_In in Hin.
  rewrite Hin in H. discriminate H.
Qed.

Definition rebuild_ok_v (e : expr) : Prop :=
  ∀ (en : rebuild_env) (enu : unbox_env)
    (C : finite_map (list decision * bool)) (ctx : option code_id)
    (ce : finite_map (list node)),
    cinv C en enu -> reprh (env_kinds en) C e = true -> names_ok unboxed e ->
    edges ctx ce e ->
    conts_ok ff ffu (continuations_of e) ->
    ∀ D : list continuation, dead_in D (live e) ->
    hoc (cc en e) -> RV D (cc en e) (uu enu e).

Lemma rebuild_rv :
  (∀ e : expr, rebuild_ok_v e)
  ∧ (∀ h : continuation_handler,
       ∀ (en : rebuild_env) (enu : unbox_env)
         (C : finite_map (list decision * bool)) (ctx : option code_id)
         (ce : finite_map (list node)) (is_exn : bool) (k : continuation),
         cinv C en enu ->
         repr_handler_h F sol cannot_change code_deps unit_code_ids codes
           unboxed changed my_closures nr up callp held held_conts
           (env_kinds en) C k (handler_decisions true sol unboxed is_exn h) h
         = true ->
         names_ok_h unboxed h ->
         FlambdaReaperFlowProofs.handler_edges (graph_of_facts F) noted deps
           cds kept_slots codes0 symbols True False ctx ce h ->
         conts_ok ff ffu (continuations_in_handler h) ->
         ∀ D : list continuation,
           dead_in D (live_conts_handler F sol code_deps codes h) ->
         ∀ dead_check : bool,
           held_out_of_code_h held held_conts
             (rebuild_handler_cc F sol cannot_change code_deps pdc
                unit_code_ids codes ff types en dead_check
                (handler_mask sol is_exn h) h)
           = true ->
           ∃ (ps : list variable) (md : handler_metadata) (hp hu : expr),
             rebuild_handler_cc F sol cannot_change code_deps pdc
               unit_code_ids codes ff types en dead_check (handler_mask sol
                 is_exn h)
               h
             = Handler ps md hp
             ∧ rebuild_handler_u true F sol cannot_change code_deps pdc
                 unit_code_ids codes unboxed ffu changed types enu dead_check
                 (handler_decisions true sol unboxed is_exn h) h
               = Handler ps md hu
             ∧ params_fit M2 CV (KS k) ps
             ∧ RV D hp hu).
Proof.
  pose proof (proj1 (rebuild_rr F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed changed my_closures ff ffu
                       noted deps cds kept_slots codes0 symbols is_local nr
                       types reach rem up callp sol_closed local_slots
                       fields_read reads_found callp_rebuilt))
    as Hold.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH en enu C ctx ce Hci Hrepr Hnames Hedges Hconts D
      HD.
    apply (let_rebuilt_v C en enu ctx ce x kind d body Hci Hrepr Hnames Hedges
             D).
    cbn [repr_expr_h] in Hrepr. apply andb_true_iff in Hrepr as [_ Hbody].
    apply (IH (bind_variables en [(x, kind)]) (ubind_variables enu [(x, kind)])
             C ctx ce (cinv_bind C en enu _ Hci) Hbody).
    + intros z Hz. apply Hnames. right. apply in_or_app. right. exact Hz.
    + exact (proj2 Hedges).
    + exact Hconts.
    + exact HD.
  - (* Let_static *)
    intros bindings body IHcode IH en enu C ctx ce Hci Hrepr Hnames Hedges
      Hconts D HD Hho.
    cbn [repr_expr_h] in Hrepr. apply andb_true_iff in Hrepr as [Hrepr Hbody].
    apply andb_true_iff in Hrepr as [Hrepr _].
    apply andb_true_iff in Hrepr as [Hbs _].
    destruct Hedges as [Hb_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HD.
    unfold cc_rebuild in Hho. rewrite cc_let_static in Hho |- *.
    rewrite u_let_static. cbn [held_out_of_code] in Hho.
    apply andb_true_iff in Hho as [Hho Hhob].
    apply andb_true_iff in Hho as [Hhov Hhok].
    apply rv_static.
    + apply (proj2 (proj2 (rr_lift MM CH CSf' (RCHf reach) (Wf ff ffu)
                              (REMf rem) held held_conts held_M))).
      * apply (bindings_rebuilt F sol cannot_change code_deps pdc
                 unit_code_ids codes unboxed changed my_closures ff ffu noted
                 deps cds kept_slots codes0 symbols nr types reach rem up callp
                 C en enu bindings); try assumption.
        -- intros id c _. exact (Hold (code_body c)).
        -- intros z Hz. apply Hnames, in_or_app. left. exact Hz.
        -- eapply conts_ok_incl; [ | exact Hconts ]. intros k Hk.
           apply in_or_app. left. exact Hk.
      * intros z Hz. unfold no_held in Hhov. rewrite forallb_forall in Hhov.
        exact (is_none_eq _ (Hhov z Hz)).
      * intros k Hk. rewrite forallb_forall in Hhok.
        exact (not_held_cont_out k (Hhok k Hk)).
    + apply (IH (bind_variables en []) (ubind_variables enu []) C ctx ce
               (cinv_bind C en enu [] Hci)).
      * exact Hbody.
      * intros z Hz. apply Hnames, in_or_app. right. exact Hz.
      * exact Hbody_edges.
      * eapply conts_ok_incl; [ | exact Hconts ]. intros k Hk.
        apply in_or_app. right. exact Hk.
      * eapply dead_in_incl; [ | exact HD ]. intros k Hk.
        apply in_or_app. right. exact Hk.
      * exact Hhob.
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH en enu C ctx ce Hci Hrepr Hnames Hedges Hconts D
      HD Hho.
    cbn [repr_expr_h] in Hrepr. cbv zeta in Hrepr.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HD.
    apply andb_true_iff in Hrepr as [Hh Hbody].
    destruct Hedges as [Hh_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    set (is_exn := handler_is_exn_handler h) in *.
    set (ds := handler_decisions true sol unboxed is_exn h) in *.
    assert (Hfacts : map is_kept_decision ds = handler_mask sol is_exn h
                     ∧ forallb decided (normed ds) = true).
    { unfold ds. destruct h as [params md hb]. cbn [repr_handler_h] in Hh.
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh Hdec].
      apply andb_true_iff in Hh as [Hlen _]. apply Nat.eqb_eq in Hlen.
      destruct (handler_params_c sol unboxed is_exn params md hb Hlen Hdec)
        as (_ & _ & Hkept).
      split; assumption. }
    destruct Hfacts as [Hkept Hdec].
    pose proof (cinv_conts C en enu [(k, ds)] Hci
                  (fun k0 ds0 (H : (k0, ds0) ∈ [(k, ds)]) =>
                     match H with
                     | or_introl Heq =>
                       eq_ind ds (fun d => forallb decided (normed d) = true)
                         Hdec ds0
                         (f_equal snd Heq)
                     | or_intror H' => match H' with end
                     end))
      as Hci'.
    cbn [map app] in Hci'. rewrite Hkept in Hci'.
    assert (Hcb : conts_ok ff ffu (continuations_of body))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H; right;
          apply in_or_app; right; exact H).
    assert (Hch : conts_ok ff ffu (continuations_in_handler h))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H; right;
          apply in_or_app; left; exact H).
    assert (HDh : dead_in D (live_conts_handler F sol code_deps codes h))
      by (eapply dead_in_incl; [ | exact HD ]; intros k0 H;
          apply in_or_app; left; exact H).
    unfold cc_rebuild in Hho. rewrite cc_let_cont in Hho. cbv zeta in Hho.
    fold is_exn in Hho.
    destruct (hoc_if _ _ _ _ Hho) as [Hhob Hhoh].
    pose proof (IH _ _ _ ctx ((k, FlambdaReaperTraversal.handler_params h)
                                :: ce) Hci' Hbody
                  (fun z H => Hnames z (in_or_app _ _ _ (or_intror H)))
                  Hbody_edges Hcb (without [k] D))
      as IHrv.
    assert (HDb : dead_in (without [k] D)
                    (live_conts F sol code_deps codes body)).
    { intros k0 Hk0 Hl. apply in_without_iff in Hk0 as [Hk0 Hne].
      apply (HD k0 Hk0). apply in_or_app. right. apply in_without_iff.
      split; assumption. }
    specialize (IHrv HDb Hhob).
    rewrite cc_let_cont, u_let_cont. cbv zeta. fold is_exn ds.
    destruct (proj1 (rv_shape M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem)
                       CV KS DK) _ _ _ IHrv)
      as [Hfc _].
    match goal with
    | |- rv _ _ _ _ _ _ _ _ _ _
           (if among k (free_continuations_of_expr ?p) then _ else _)
           (if among k (free_continuations_of_expr ?q) then _ else _) =>
      destruct (among k (free_continuations_of_expr q)) eqn:Hku;
      [ assert (Hkc : among k (free_continuations_of_expr p) = true)
      | assert (Hnk : k ∉ free_continuations_of_expr q)
          by (intros Hin; apply among_In in Hin; rewrite Hin in Hku;
              discriminate Hku);
        destruct (among k (free_continuations_of_expr p)) ]
    end.
    + apply among_In. apply among_In in Hku.
      destruct (Hfc k Hku) as [Hin | Hin]; [ exact Hin | ].
      apply in_without_iff in Hin as [_ Hin]. exfalso. apply Hin.
      left. reflexivity.
    + rewrite Hkc.
      destruct (IHh en enu C ctx ce is_exn k Hci Hh
                  (fun z H => Hnames z (in_or_app _ _ _ (or_introl H)))
                  Hh_edges Hch D HDh true (Hhoh Hkc))
        as (ps & md & hp & hu & Hp & Hu & Hps & Hhrv).
      fold ds in Hu. rewrite Hp, Hu. apply rv_let_cont; assumption.
    + apply rv_let_cont_never; [ exact Hnk | ].
      exact (proj1 (rv_dead_shadow M2 CH CSf' (RCHf reach) (Wf ff ffu)
                      (REMf rem) CV KS DK D _ _ k IHrv Hnk)).
    + exact (proj2 (rv_dead_shadow M2 CH CSf' (RCHf reach) (Wf ff ffu)
                      (REMf rem) CV KS DK D _ _ k IHrv Hnk)).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH en enu C ctx ce Hci Hrepr Hnames Hedges
      Hconts Dd HDd Hho.
    cbn [repr_expr_h] in Hrepr. cbv zeta in Hrepr.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HDd.
    set (D' := without (map fst handlers) Dd).
    assert (Hcb : conts_ok ff ffu (continuations_of body))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H;
          apply in_or_app; right; exact H).
    assert (HD' : dead_in D'
                    (flat_map (fun '(_, h) =>
                                 live_conts_handler F sol code_deps codes h)
                       handlers
                     ++ live_conts F sol code_deps codes body)).
    { intros k0 Hk0 Hl. apply in_without_iff in Hk0 as [Hk0 Hne].
      apply (HDd k0 Hk0). apply in_without_iff. split; assumption. }
    assert (HDb : dead_in D' (live_conts F sol code_deps codes body))
      by (eapply dead_in_incl; [ | exact HD' ]; intros k0 H;
          apply in_or_app; right; exact H).
    apply andb_true_iff in Hrepr as [Hhs Hbody].
    rewrite forallb_forall in Hhs.
    destruct Hedges as [Hhs_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    set (D := map (fun '(k, h) =>
                     (k, handler_decisions true sol unboxed false h))
                handlers).
    assert (HC : map (fun '(k, h) =>
                        (k,
                         (normed (handler_decisions true sol unboxed false h),
                          true)))
                   handlers
                 = map (fun '(k, ds) => (k, (normed ds, true))) D)
      by (unfold D; rewrite map_map; apply map_ext; intros [k h];
          reflexivity).
    rewrite HC in Hhs, Hbody.
    assert (Hfacts : ∀ k h, (k, h) ∈ handlers ->
              map is_kept_decision (handler_decisions true sol unboxed false h)
              = handler_mask sol false h
              ∧ forallb decided
                  (normed (handler_decisions true sol unboxed false h))
                = true).
    { intros k [params md hb] Hin. specialize (Hhs _ Hin).
      cbn beta iota in Hhs. cbn [repr_handler_h] in Hhs.
      apply andb_true_iff in Hhs as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh Hdec].
      apply andb_true_iff in Hh as [Hlen _]. apply Nat.eqb_eq in Hlen.
      destruct (handler_params_c sol unboxed false params md hb Hlen Hdec)
        as (_ & _ & Hkept).
      split; assumption. }
    assert (Hmasks : map (fun '(k, h) => (k, handler_mask sol false h))
                       handlers
                     = map (fun '(k, ds) => (k, map is_kept_decision ds)) D).
    { unfold D. rewrite map_map. apply map_ext_in. intros [k h] Hin.
      rewrite (proj1 (Hfacts k h Hin)). reflexivity. }
    assert (HD : ∀ k ds, (k, ds) ∈ D -> forallb decided (normed ds) = true).
    { intros k ds Hin. unfold D in Hin.
      apply in_map_iff in Hin as ([k' h] & Heq & Hin).
      injection Heq as <- <-. exact (proj2 (Hfacts k' h Hin)). }
    pose proof (cinv_conts C en enu D Hci HD) as Hci'.
    rewrite <- Hmasks in Hci'.
    set (C' := map (fun '(k, ds) => (k, (normed ds, true))) D ++ C) in *.
    set (en' := bind_continuations en
                  (map (fun '(k, h) => (k, handler_mask sol false h))
                     handlers)) in *.
    set (enu' := ubind_continuations enu D) in *.
    unfold cc_rebuild in Hho. rewrite cc_let_cont_rec in Hho. cbv zeta in Hho.
    fold en' in Hho. cbn [held_out_of_code] in Hho.
    apply andb_true_iff in Hho as [Hhoh Hhob].
    rewrite forallb_forall in Hhoh.
    pose proof (IH en' enu' C' ctx
                  (FlambdaReaperFlowProofs.rec_conts ce handlers) Hci' Hbody
                  (fun z H => Hnames z (in_or_app _ _ _ (or_intror H)))
                  Hbody_edges Hcb D' HDb Hhob)
      as IHrv.
    assert (Hhandlers :
      ∀ hs : list (continuation * continuation_handler),
        (∀ k h, (k, h) ∈ hs -> (k, h) ∈ handlers) ->
        RVh D'
          (map (fun '(k, h) =>
                  (k, rebuild_handler_cc F sol cannot_change code_deps pdc
                        unit_code_ids codes ff types en' false
                        (handler_mask sol false h) h))
             hs)
          (map (fun '(k, h) =>
                  (k, rebuild_handler_u true F sol cannot_change
                        code_deps pdc unit_code_ids codes unboxed ffu changed
                          types
                        enu' false (handler_decisions true sol unboxed false h)
                        h))
             hs)).
    { induction hs as [ | [k h] hs IHhs]; intros Hsub;
        [ apply rv_handlers_nil | ].
      assert (Hin : (k, h) ∈ handlers) by (apply Hsub; left; reflexivity).
      assert (Hhok : held_out_of_code_h held held_conts
                       (rebuild_handler_cc F sol cannot_change code_deps pdc
                          unit_code_ids codes ff types en' false
                          (handler_mask sol false h) h)
                     = true).
      { refine (Hhoh (k, _) _). apply in_map_iff. exists (k, h).
        split; [ reflexivity | exact Hin ]. }
      destruct (IHh k h Hin en' enu' C' ctx
                  (FlambdaReaperFlowProofs.rec_conts ce handlers) false k Hci'
                  (Hhs _ Hin))
        with (dead_check := false) (D := D')
        as (ps & md & hp & hu & Hp & Hu & Hps & Hhrv).
      { intros z Hz. apply Hnames, in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | exact Hz ]. }
      { exact (every_in _ _ (k, h) Hhs_edges Hin). }
      { eapply conts_ok_incl; [ | exact Hconts ]. intros k0 Hk0.
        apply in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | right; exact Hk0 ]. }
      { eapply dead_in_incl; [ | exact HD' ]. intros k0 Hk0.
        apply in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | exact Hk0 ]. }
      { exact Hhok. }
      cbn [map]. rewrite Hp, Hu.
      apply rv_handlers_cons; [ exact Hps | exact Hhrv | ].
      apply IHhs. intros k' h' H'. apply Hsub. right. exact H'. }
    rewrite cc_let_cont_rec, u_let_cont_rec. cbv zeta. fold en'.
    fold D. fold enu'.
    apply rv_let_cont_rec;
      (rewrite map_map;
       replace (map (fun x => fst (let '(k, h) := x in _)) handlers)
         with (map fst handlers)
         by (apply map_ext; intros [k h]; reflexivity));
      [ apply Hhandlers; auto | exact IHrv ].
  - (* Apply *)
    intros ap en enu C ctx ce Hci Hrepr Hnames _ Hconts D HD _.
    cbn [repr_expr_h] in Hrepr.
    apply andb_true_iff in Hrepr as [Hrepr Hcall].
    apply andb_true_iff in Hrepr as [Hrepr Hexn].
    apply andb_true_iff in Hrepr as [Hvars Hcont].
    cbn [continuations_of continuations_in_apply] in Hconts.
    pose proof (callp_rebuilt C en enu ap D Hci Hcall Hnames
                  (proj1 (Hconts _ (or_intror (or_introl eq_refl))))
                  (proj2 (Hconts _ (or_intror (or_introl eq_refl)))) HD)
      as Hrr.
    rewrite <- (app_nil_r D).
    apply (proj1 (rr_lift MM CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) held
                    held_conts held_M) D _ _ Hrr []).
    + intros z Hz. unfold cc_rebuild in Hz. cbn [rebuild_expr_cc] in Hz.
      destruct (proj1 (rebuild_apply_cc_names F sol cannot_change code_deps pdc
                         unit_code_ids codes ff types en ap) z Hz)
        as [Hin | Hge].
      * unfold no_held in Hvars. rewrite forallb_forall in Hvars.
        exact (is_none_eq _ (Hvars z Hin)).
      * destruct (lookup z held) as [shs | ] eqn:Hz'; [ | reflexivity ].
        exfalso. destruct (held_ok z shs Hz') as (_ & _ & _ & Hlt). lia.
    + intros k Hk. unfold cc_rebuild in Hk. cbn [rebuild_expr_cc] in Hk.
      destruct (proj2 (rebuild_apply_cc_names F sol cannot_change code_deps pdc
                         unit_code_ids codes ff types en ap) k Hk)
        as [-> | [-> | ->]].
      * split; [ exact (not_held_cont_out _ Hcont) | intros [] ].
      * split; [ exact (not_held_cont_out _ Hexn) | intros [] ].
      * split; [ intros Hin; exact (held_conts_ff ff Hin eq_refl)
               | intros [] ].
  - (* Apply_cont *)
    intros ac en enu C ctx ce Hci Hrepr Hnames _ _ D HD _.
    unfold cc_rebuild, u_rebuild. cbn [rebuild_expr_cc rebuild_expr_u].
    cbn [repr_expr_h] in Hrepr.
    exact (apply_cont_rebuilt_v C en enu ac D Hci Hrepr Hnames HD).
  - (* Switch *)
    intros scrutinee arms en enu C ctx ce Hci Hrepr Hnames _ _ D HD _.
    cbn [repr_expr_h] in Hrepr. apply andb_true_iff in Hrepr as [Hs Harms].
    apply andb_true_iff in Hs as [Hs Hsh].
    unfold cc_rebuild, u_rebuild. cbn [rebuild_expr_cc rebuild_expr_u].
    exact (switch_rebuilt_v C en enu scrutinee arms Hci Hs Hsh Harms Hnames D
             HD).
  - (* Invalid *)
    unfold rebuild_ok_v. intros. apply rv_invalid.
  - (* Handler *)
    intros params md handler IH en enu C ctx ce is_exn k Hci Hrepr Hnames
      Hedges Hconts D HD dc Hho.
    cbn [repr_handler_h] in Hrepr.
    apply andb_true_iff in Hrepr as [Hrepr Hbody].
    apply andb_true_iff in Hrepr as [Hrepr Hpf].
    apply andb_true_iff in Hrepr as [Hrepr Hps].
    apply andb_true_iff in Hrepr as [Hrepr Hdec].
    apply andb_true_iff in Hrepr as [Hlen _].
    apply Nat.eqb_eq in Hlen.
    destruct (handler_params_c sol unboxed is_exn params md handler Hlen Hdec)
      as (Hfst & Hsnd & Hkept).
    cbn [rebuild_handler_cc held_out_of_code_h] in Hho |- *.
    rewrite u_rebuild_handler_c. cbv zeta.
    rewrite (u_handler_metadata_decided sol unboxed types is_exn params md
               handler Hlen Hdec).
    rewrite Hfst.
    eexists _, _, _, _. split; [ reflexivity | split; [ reflexivity | ] ].
    unfold names_ok_h in Hnames. cbn [variables_in_handler] in Hnames.
    split.
    + apply params_fit_kept.
      * rewrite <- Hkept. exact Hpf.
      * apply filter_kept_forallb. apply forallb_forall. intros x Hx.
        apply (plain_c_var_M' unboxed changed x).
        -- exact (proj1 (forallb_forall _ params) Hps x Hx).
        -- apply Hnames, in_or_app. left. exact Hx.
    + revert Hho. destruct (dc && _); intros Hho; [ apply rv_invalid | ].
      apply (IH (bind_variables en (with_kinds params (hm_params_kinds md)))
               (ubind_variables enu (with_kinds params (hm_params_kinds md)))
               C ctx ce).
      * apply cinv_bind. exact Hci.
      * cbn [env_kinds bind_variables bind_variables_then].
        rewrite (with_kinds_combine params _ Hlen). exact Hbody.
      * intros z Hz. apply Hnames, in_or_app. right. exact Hz.
      * exact Hedges.
      * exact Hconts.
      * exact HD.
      * exact Hho.
Qed.

(* ======================================================================== *)
(* The fragment with the uses of the carriers derived                       *)
(* ======================================================================== *)

(* [rebuild_rv] for the fragment of
   FlambdaReaperUnboxingRefinesClosuresHeldUsesSpec.v ([repr_expr_hd]),
   whose [Let]s of carriers do not check the uses of the carriers aliased
   or read from, nor that of the changed name of a field of shape
   [Some r]: where the name bound is used, the tables give them a use, by
   the edges of the [Let] ([has_usage_alias], [has_usage_accessor]); the
   changed name of a field used has one where the table of the uses of
   fields is that of the rules ([field_used_usage]). *)

Local Abbreviation reprhd kinds C e :=
  (repr_expr_hd F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up callp held held_conts kinds C e).

Lemma used_in_of_usage (kinds : finite_map flambda_kind) (y : variable) :
  s_has_usage sol (Node_variable y) = true -> used_in sol kinds y = true.
Proof.
  intros H. unfold used_in, is_var_used.
  destruct (match lookup y kinds with Some kind => kind | None => Value end);
    first [ reflexivity | exact H ].
Qed.

Lemma usage_of_var_used (x : variable) (kind : flambda_kind) :
  kind_ok kind = true -> is_var_used sol x kind = true ->
  s_has_usage sol (Node_variable x) = true.
Proof.
  unfold kind_ok, is_var_used. intros Hk H.
  destruct kind; first [ exact H | discriminate Hk ].
Qed.

(* The edges of the [Let]s of carriers. *)
Lemma held_alias_edge (ctx : option code_id) (ce : finite_map (list node))
    (x y : variable) (kind : flambda_kind) (body : expr) :
  edges ctx ce (Let x kind (Simple (Var y)) body) ->
  g_alias (graph_of_facts F) (Node_variable x) (Node_variable y).
Proof. intros [[H _] _]. exact H. Qed.

Lemma held_load_edge (ctx : option code_id) (ce : finite_map (list node))
    (x : variable) (kind : flambda_kind) (bk : block_access_kind)
    (mut : mutability) (field : Z) (y : variable) (body : expr) :
  edges ctx ce
    (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body) ->
  g_accessor (graph_of_facts F) (Node_variable x)
    (Field_block (Z.to_nat field) Value) (Node_variable y).
Proof. intros [[_ [H _]] _]. exact H. Qed.

Lemma held_block_edges (ctx : option code_id) (ce : finite_map (list node))
    (x : variable) (kind : flambda_kind) (bk : block_kind)
    (args : list simple) (body : expr) :
  edges ctx ce (Let x kind (Prim (Variadic (Make_block bk)) args) body) ->
  ∀ (n : nat) (s : simple),
    nth_error args n = Some s ->
    g_constructor (graph_of_facts F) (Node_variable x) (Field_block n Value)
      (node_of_simple s).
Proof. intros [[_ [H _]] _]. exact H. Qed.

(* A field of a block that the table gives a use, the table of the uses of
   fields being that of the rules: the name held in it has a use. *)
Lemma field_used_usage
    (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    (x y : node) (i : nat) :
  g_constructor (graph_of_facts F) x (Field_block i Value) y ->
  s_field_used sol x (Field_block i Value) = true ->
  s_has_usage sol y = true.
Proof.
  intros Hc Hf.
  assert (Hloc : is_local (Field_block i Value) = false).
  { destruct (is_local (Field_block i Value)) eqn:H; [ | reflexivity ].
    destruct (local_slots _ H) as [(w & Hw) | (fs & Hfs)]; discriminate. }
  assert (Hany : s_any_usage sol x = true -> s_has_usage sol y = true).
  { intros Ha. apply (has_usage_any _ _ _ sol_closed).
    exact (any_usage_constructor _ _ _ sol_closed x _ y Ha Hc Hloc). }
  destruct (Hexact x _ Hf) as (from & _ & H).
  destruct H as [[Ha _] | [(usage & v & Hus & Hacc & Hv)
                          | [(z & Ha & _) | (usage & v & _ & _ & Ha & _)]]];
    try exact (Hany Ha).
  destruct (s_any_usage sol x) eqn:Ha; [ exact (Hany eq_refl) | ].
  apply (has_usage_alias _ _ _ sol_closed v y Hv).
  exact (alias_constructor_usage _ _ _ sol_closed x usage _ v y Hc Hus Ha
           Hacc).
Qed.

Lemma block_fields_fit_d
    (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    (en : rebuild_env) (x : variable) :
  ∀ (args : list simple) (i : nat) (shs : shape),
    block_fields_ok_d sol unboxed changed held (env_kinds en) x i shs args
    = true ->
    (∀ (n : nat) (s : simple),
       nth_error args n = Some s ->
       g_constructor (graph_of_facts F) (Node_variable x)
         (Field_block (i + n) Value) (node_of_simple s)) ->
    (∀ z, z ∈ variables_in_simples args -> fresh z) ->
    ∀ (n : nat) (s : simple),
      nth_error (rebuild_fields sol en (Node_variable x) i args) n = Some s ->
      field_arg_ok M2 CH (nth n shs None) s.
Proof.
  induction args as [ | a args IH]; intros i shs Hok Hcons Hz n s Hs;
    [ destruct n; discriminate Hs | ].
  cbn [block_fields_ok_d] in Hok.
  apply andb_true_iff in Hok as [Hok Hrest].
  apply andb_true_iff in Hok as [Hpn Hcase].
  apply andb_true_iff in Hpn as [Hpa Hna].
  assert (Haz : ∀ z, z ∈ variables_in_simple a -> fresh z)
    by (intros z H; apply Hz; unfold variables_in_simples; cbn [flat_map];
        apply in_or_app; left; exact H).
  destruct n as [ | n]; cbn [rebuild_fields nth_error] in Hs.
  - injection Hs as <-.
    destruct shs as [ | o shs]; cbn [hd] in Hcase; cbn [nth];
      [ | destruct o as [r | ] ].
    + destruct (field_used sol _ _) eqn:Hf; [ | reflexivity ].
      rewrite orb_false_r in Hcase.
      apply plain_simple_M2; [ exact (not_held_rewrite en a Hna) | ].
      apply (rewrite_plain_M' sol unboxed changed).
      apply (plain_c_M' unboxed changed a); [ | exact Haz ].
      unfold plain_c. rewrite Hpa. exact Hcase.
    + destruct a as [y | | ]; try discriminate Hcase.
      apply andb_true_iff in Hcase as [Hch Hf].
      assert (Hused : used_in sol (env_kinds en) y = true).
      { apply used_in_of_usage.
        apply (field_used_usage Hexact (Node_variable x) (Node_variable y) i);
          [ | exact Hf ].
        rewrite <- (Nat.add_0_r i). exact (Hcons 0 (Var y) eq_refl). }
      rewrite Hf.
      cbn [rewrite_simple]. unfold used_in in Hused. unfold kind_of_variable.
      rewrite Hused. exists y. split; [ reflexivity | ].
      rewrite (CHf_var unboxed changed y);
        [ | apply Haz; left; reflexivity ].
      apply repr_option_eqb_eq in Hch. exact Hch.
    + destruct (field_used sol _ _) eqn:Hf; [ | reflexivity ].
      rewrite orb_false_r in Hcase.
      apply plain_simple_M2; [ exact (not_held_rewrite en a Hna) | ].
      apply (rewrite_plain_M' sol unboxed changed).
      apply (plain_c_M' unboxed changed a); [ | exact Haz ].
      unfold plain_c. rewrite Hpa. exact Hcase.
  - assert (Hz' : ∀ z, z ∈ variables_in_simples args -> fresh z)
      by (intros z H; apply Hz; unfold variables_in_simples; cbn [flat_map];
          apply in_or_app; right; exact H).
    assert (Hcons' : ∀ (n : nat) (s : simple),
               nth_error args n = Some s ->
               g_constructor (graph_of_facts F) (Node_variable x)
                 (Field_block (S i + n) Value) (node_of_simple s)).
    { intros n' s' Hs'. replace (S i + n') with (i + S n') by lia.
      exact (Hcons (S n') s' Hs'). }
    pose proof (IH (S i) (tl shs) Hrest Hcons' Hz' n s Hs) as H'.
    destruct shs as [ | o shs]; [ destruct n; exact H' | exact H' ].
Qed.

Lemma block_fields_plain_d (kinds : finite_map flambda_kind) (x : variable) :
  ∀ (args : list simple) (i : nat) (shs : shape),
    block_fields_ok_d sol unboxed changed held kinds x i shs args = true ->
    forallb (FlambdaReaperUnboxingRefinesSpec.plain_simple unboxed) args
    = true.
Proof.
  induction args as [ | a args IH]; intros i shs H; [ reflexivity | ].
  cbn [block_fields_ok_d] in H. apply andb_true_iff in H as [H Hrest].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [Ha _].
  cbn [forallb]. rewrite Ha. exact (IH _ _ Hrest).
Qed.

Lemma held_let_rebuilt_d
    (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ctx : option code_id)
    (ce : finite_map (list node)) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  kind_ok kind = true ->
  edges ctx ce (Let x kind d body) ->
  cinv C en enu ->
  held_let_ok_d sol unboxed changed held (env_kinds en) x d = true ->
  (∀ z, z ∈ x :: variables_in_named d -> fresh z) ->
  ∀ D : list continuation,
  (hoc (cc (bind_variables en [(x, kind)]) body) ->
   RV D (cc (bind_variables en [(x, kind)]) body)
     (uu (ubind_variables enu [(x, kind)]) body)) ->
  hoc (cc en (Let x kind d body)) ->
  RV D (cc en (Let x kind d body)) (uu enu (Let x kind d body)).
Proof.
  intros Hkind Hedges Hci Hok Hz D IHrv.
  assert (Hxf : fresh x) by (apply Hz; left; reflexivity).
  assert (Hdf : ∀ z, z ∈ variables_in_named d -> fresh z)
    by (intros z H; apply Hz; right; exact H).
  unfold cc_rebuild, u_rebuild in *. cbn [rebuild_expr_cc rebuild_expr_u].
  unfold is_pending_projection.
  rewrite (ci_proj _ _ _ Hci), (ci_proj_u _ _ _ Hci).
  rewrite (rebuild_named_kinds sol en (ue_env enu) x d
             (eq_sym (ci_kinds _ _ _ Hci))).
  unfold held_let_ok_d in Hok.
  destruct (lookup x held) as [shs | ] eqn:Hx.
  - destruct (held_ok x shs Hx) as (Hxu & Hxc & _ & _).
    change (unboxed_of_node unboxed (Node_variable x))
      with (fields_of unboxed x).
    rewrite Hxu, Hxc.
    destruct d as [s | p args | | | | | ]; try discriminate Hok.
    + destruct s as [y | | ]; try discriminate Hok.
      destruct (lookup y held) as [shs' | ] eqn:Hy; [ | discriminate Hok ].
      rename Hok into Heq.
      destruct (held_ok y shs' Hy) as (Hyu & _ & _ & _).
      cbn beta iota.
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind) eqn:Hxused; [ | exact IHrv ].
      assert (Hused : used_in sol (env_kinds en) y = true).
      { apply used_in_of_usage.
        apply (has_usage_alias _ _ _ sol_closed (Node_variable x));
          [ exact (usage_of_var_used x kind Hkind Hxused) | ].
        apply (alias_input _ _ _ sol_closed).
        exact (held_alias_edge ctx ce x y kind body Hedges). }
      unfold rebuild_let_u. cbn [field_read].
      rewrite (named_plain_u sol unboxed (ue_env enu) x (Simple (Var y))).
      2: { cbn [named_plain plain_simple]. unfold plain_variable,
             Keyed.is_bound. unfold fields_of in Hyu. rewrite Hyu.
           rewrite (Hdf y (or_introl eq_refl)). reflexivity. }
      cbn [rebuild_named rewrite_simple]. unfold kind_of_variable.
      rewrite (ci_kinds _ _ _ Hci). unfold used_in in Hused. rewrite Hused.
      intros Hho.
      apply rv_alias_held with (shs := shs') (shs' := shs);
        [ exact Hy | exact Hx | exact (shapes_eqb_eq _ _ Heq)
        | exact (IHrv Hho) ].
    + destruct p as [p | p | p | p | p]; try discriminate Hok;
        destruct p as [[tag] | ]; try discriminate Hok.
      cbn beta iota.
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind); [ | exact IHrv ].
      unfold rebuild_let_u. cbn [field_read].
      rewrite (named_plain_u sol unboxed (ue_env enu) x _).
      2: { cbn [named_plain]. apply strong_simples; [ | exact Hdf ].
           exact (block_fields_plain_d _ _ _ _ _ Hok). }
      intros Hho. cbn [rebuild_named].
      apply rv_block with (shs := shs); [ exact Hx | | exact (IHrv Hho) ].
      intros n s Hs.
      rewrite <- (ci_kinds _ _ _ Hci) in Hok.
      exact (block_fields_fit_d Hexact (ue_env enu) x args 0 shs Hok
               (held_block_edges ctx ce x kind _ args body Hedges) Hdf n s
               Hs).
  - destruct d as [ | p args | | | | | ]; try discriminate Hok.
    destruct p as [p | p | p | p | p]; try discriminate Hok;
      destruct p; try discriminate Hok.
    destruct args as [ | [y | | ] [ | ]]; try discriminate Hok.
    lazymatch goal with
    | |- context [Prim (Unary (Block_load ?b ?m ?f)) _] =>
      rename b into bk, m into mut, f into field
    end.
    destruct (lookup y held) as [shs | ] eqn:Hy; [ | discriminate Hok ].
    rename Hok into Hshape.
    destruct (held_ok y shs Hy) as (Hyu & Hyc & _ & _).
    assert (Hyf : fresh y) by (apply Hdf; left; reflexivity).
    pose proof (named_plain_load (Block_load bk mut field) y Hyu Hyf) as Hnp.
    assert (Hxu : fields_of unboxed x = None).
    { destruct (nth _ shs None) as [r | ].
      - apply andb_true_iff in Hshape as [_ Hp].
        cbn [FlambdaReaperUnboxingRefinesSpec.plain_simple] in Hp.
        unfold FlambdaReaperUnboxingRefinesSpec.plain_variable,
          Keyed.is_bound in Hp.
        unfold fields_of. destruct (Keyed.lookup _ _ _);
          [ discriminate Hp | reflexivity ].
      - unfold plain_c in Hshape. apply andb_true_iff in Hshape as [Hp _].
        cbn [FlambdaReaperUnboxingRefinesSpec.plain_simple] in Hp.
        unfold FlambdaReaperUnboxingRefinesSpec.plain_variable,
          Keyed.is_bound in Hp.
        unfold fields_of. destruct (Keyed.lookup _ _ _);
          [ discriminate Hp | reflexivity ]. }
    change (unboxed_of_node unboxed (Node_variable x))
      with (fields_of unboxed x).
    rewrite Hxu. cbn beta iota.
    destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
    destruct (is_var_used sol x kind) eqn:Hxused; [ | exact IHrv ].
    assert (Hused : used_in sol (env_kinds en) y = true).
    { apply used_in_of_usage.
      apply (has_usage_accessor _ _ _ sol_closed (Node_variable x)
               (Field_block (Z.to_nat field) Value));
        [ exact (usage_of_var_used x kind Hkind Hxused) | ].
      exact (held_load_edge ctx ce x kind bk mut field y body Hedges). }
    assert (Hlet : ∀ b : expr,
              rebuild_let_u sol unboxed changed (ue_env enu) x kind
                (Prim (Unary (Block_load bk mut field)) [Var y]) b
              = Let x kind
                  (rebuild_named sol (ue_env enu) x
                     (Prim (Unary (Block_load bk mut field)) [Var y])) b).
    { intros b. unfold rebuild_let_u. cbn [field_read unboxed_of changed_of].
      change (unboxed_of_node unboxed (Node_variable y))
        with (fields_of unboxed y).
      rewrite Hyu. rewrite Hyc.
      rewrite (named_plain_u sol unboxed (ue_env enu) x _ Hnp).
      reflexivity. }
    assert (Hrn : rebuild_named sol (ue_env enu) x
                    (Prim (Unary (Block_load bk mut field)) [Var y])
                  = Prim (Unary (Block_load bk mut field)) [Var y]).
    { cbn [rebuild_named map rewrite_simple]. unfold kind_of_variable.
      rewrite (ci_kinds _ _ _ Hci). unfold used_in in Hused.
      rewrite Hused. reflexivity. }
    destruct (changed_of_node changed (Node_variable x)) as [r0 | ] eqn:Hxc;
      [ unfold rebuild_changed_binding | ];
      rewrite Hlet, Hrn; intros Hho;
      (eapply rv_load_held; [ exact Hy | | exact (IHrv Hho) ]);
      destruct (nth (Z.to_nat field) shs None) as [r | ] eqn:Hn.
    + apply andb_true_iff in Hshape as [Hch _].
      apply repr_option_eqb_eq in Hch. unfold changed_name in Hch.
      rewrite (CHf_var unboxed changed x Hxf). exact Hch.
    + unfold plain_c in Hshape. apply andb_true_iff in Hshape as [_ Hnc].
      cbn [not_changed] in Hnc. unfold changed_name in Hnc.
      rewrite Hxc in Hnc. discriminate Hnc.
    + apply andb_true_iff in Hshape as [Hch _].
      apply repr_option_eqb_eq in Hch. unfold changed_name in Hch.
      rewrite Hxc in Hch. discriminate Hch.
    + apply plain_variable_M2; [ exact Hx | ].
      apply (plain_c_var_M' unboxed changed x); [ exact Hshape | exact Hxf ].
Qed.

Lemma let_rebuilt_v_d
    (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    (C : finite_map (list decision * bool))
    (en : rebuild_env) (enu : unbox_env) (ctx : option code_id)
    (ce : finite_map (list node)) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  cinv C en enu ->
  reprhd (env_kinds en) C (Let x kind d body) = true ->
  names_ok unboxed (Let x kind d body) ->
  edges ctx ce (Let x kind d body) ->
  ∀ D : list continuation,
  (hoc (cc (bind_variables en [(x, kind)]) body) ->
   RV D (cc (bind_variables en [(x, kind)]) body)
     (uu (ubind_variables enu [(x, kind)]) body)) ->
  hoc (cc en (Let x kind d body)) ->
  RV D (cc en (Let x kind d body)) (uu enu (Let x kind d body)).
Proof.
  intros Hci Hrepr Hnames Hedges D IHrv.
  cbn [repr_expr_hd] in Hrepr.
  apply andb_true_iff in Hrepr as [Hrepr _].
  apply andb_true_iff in Hrepr as [Hkind Hbind].
  pose proof Hedges as Hedges_let.
  destruct Hedges as [Hnamed_edges _].
  unfold names_ok in Hnames. cbn [variables_of] in Hnames.
  assert (Hxf : fresh x) by (apply Hnames; left; reflexivity).
  assert (Hdf : ∀ z, z ∈ variables_in_named d -> fresh z)
    by (intros z Hz; apply Hnames; right; apply in_or_app; left; exact Hz).
  apply orb_true_iff in Hbind as [Hbind | Hheld].
  2: { refine (held_let_rebuilt_d Hexact C en enu ctx ce x kind d body Hkind
                 Hedges_let Hci Hheld _ D IHrv).
       intros z [<- | Hz]; [ exact Hxf | exact (Hdf z Hz) ]. }
  apply andb_true_iff in Hbind as [Hnh Hbind].
  unfold no_held in Hnh. rewrite forallb_forall in Hnh.
  assert (Hxh : lookup x held = None)
    by (apply is_none_eq; apply Hnh; left; reflexivity).
  assert (Hdh : ∀ z, z ∈ variables_in_named d -> lookup z held = None)
    by (intros z Hz; apply is_none_eq; apply Hnh; right; exact Hz).
  unfold cc_rebuild, u_rebuild in *. cbn [rebuild_expr_cc rebuild_expr_u].
  unfold is_pending_projection.
  rewrite (ci_proj _ _ _ Hci), (ci_proj_u _ _ _ Hci).
  rewrite (rebuild_named_kinds sol en (ue_env enu) x d
             (eq_sym (ci_kinds _ _ _ Hci))).
  assert (Hkd : ∀ s, simple_is_dead sol (ue_env enu) s
                     = simple_is_dead sol en s)
    by (intros s; destruct s; cbn; try reflexivity;
        unfold kind_of_variable; rewrite (ci_kinds _ _ _ Hci); reflexivity).
  unfold changed_name in Hbind.
  change (unboxed_of_node unboxed (Node_variable x)) with (fields_of unboxed x).
  assert (Hun : is_unboxed_name unboxed (Node_variable x)
                = negb (is_none (fields_of unboxed x)))
    by (unfold is_unboxed_name, Keyed.is_bound, fields_of;
        destruct (Keyed.lookup _ _ _); reflexivity).
  destruct (fields_of unboxed x) as [fields | ] eqn:Hx;
    destruct (changed_of_node changed (Node_variable x)) as [r | ] eqn:Hxc;
    try discriminate Hbind.
  - (* An unboxed variable. *)
    assert (HxM : fields_of MM x = Some fields)
      by (rewrite fields_of_M', Hxc; exact Hx).
    assert (HxCH : CH x = None)
      by (rewrite (CHf_var unboxed changed x Hxf); exact Hxc).
    assert (HxF : among x (field_variables MM) = false)
      by (rewrite field_variables_M'; exact Hxf).
    assert (HxM2 : fields_of M2 x = Some fields)
      by (rewrite fields_of_MH by exact Hxh; exact HxM).
    assert (HxF2 : among x (field_variables M2) = false)
      by (rewrite field_variables_MH; exact HxF).
    apply orb_true_iff in Hbind as [Hb | Hslot].
    + apply andb_true_iff in Hb as [Hub Hnc].
      apply (strong_unboxed_binding unboxed sol _ x kind d fields Hub) in Hdf.
      rename Hdf into Hub'.
      destruct (unboxed_binding_cases sol unboxed _ x kind d fields Hub')
        as (-> & [(tag & args & -> & Hfields)
                 | [(bn & c & -> & Hc & Hfields)
                   | [(y & fields_y & -> & Hne & Hy & Hflat & Hyused)
                     | (bk & mut & i & y & fy & nested & -> & Hne & Hy & Hny
                        & Halike)]]]);
        cbn beta iota;
        (destruct (is_dead_var sol x Value) eqn:Hdead;
         [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x Value) eqn:Hused;
         [ | exact IHrv ]);
        cbn iota.
      * (* A block. *)
        cbn [rebuild_named]. simpl in Hnamed_edges.
        destruct Hnamed_edges as [_ Hnamed_edges].
        destruct (bind_block_fields_lets2 sol unboxed (ue_env enu) x tag args
                    fields)
          with (body := rebuild_expr_u true F sol cannot_change code_deps
                          pdc unit_code_ids codes unboxed ffu changed types
                          (ubind_variables enu [(x, Value)]) body)
          as (ls & Hl & Hentries).
        { intros f u Hin.
          destruct (Hfields f u Hin) as (i & a & -> & Hnth & Hkind' & Hcase).
          rewrite kinds_env_kind in Hkind'.
          destruct (field_kept F sol unboxed is_local sol_closed local_slots
                      fields_read x fields _ u a (ue_env enu) Hx Hin
                      (proj1 Hnamed_edges i a Hnth) eq_refl)
            as [Hused' Hkept].
          exists i, a. repeat split; try assumption.
          destruct a; cbn [simple_kind] in Hkind' |- *;
            [ | reflexivity | exact Hkind' ].
          unfold kind_of_variable in Hkind' |- *.
          rewrite (ci_kinds _ _ _ Hci). exact Hkind'. }
        unfold rebuild_unboxed_binding. rewrite Hl.
        intros Hho.
        apply (rv_alloc M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ fields ls); try assumption.
        -- apply alloc_entries_MH;
             [ intros z Hz; apply Hdh;
               exact (rebuild_named_vars (ue_env enu) x
                        (Prim (Variadic (Make_block (Block_kind_values tag)))
                           args) z Hz)
             | ].
           apply alloc_entries_MM; [ | exact Hentries ].
           cbn [named_simples]. apply not_changed_fields. exact Hnc.
        -- intros q0 args0 Hq0; discriminate Hq0.
        -- exact (IHrv Hho).
      * (* A boxed number. *)
        simpl in Hnamed_edges. destruct Hnamed_edges as [_ Hnamed_edges].
        unfold no_changed in Hnc. cbn [named_simples forallb] in Hnc.
        rewrite andb_true_r in Hnc.
        destruct (bind_boxed_number_lets unboxed x bn c fields
                    (rebuild_named sol (ue_env enu) x
                       (Prim (Unary (Box_number bn)) [c])) Hc)
          with (body := rebuild_expr_u true F sol cannot_change code_deps
                          pdc unit_code_ids codes unboxed ffu changed types
                          (ubind_variables enu [(x, Value)]) body)
          as (ls & Hl & Hentries).
        { intros Hne. destruct fields as [ | [f u] fields]; [ easy | ].
          destruct (Hfields f u (or_introl eq_refl)) as (v & -> & ->).
          destruct (field_kept F sol unboxed is_local sol_closed local_slots
                      fields_read x _ _ (Not_unboxed v) c (ue_env enu) Hx
                      (or_introl eq_refl) (proj1 Hnamed_edges) eq_refl)
            as [Hused' Hkept].
          cbn [rebuild_named]. unfold field_used. rewrite Hused'. simpl.
          rewrite (kept_rewrite sol _ c Hkept). reflexivity. }
        { intros f u Hin. exact (Hfields f u Hin). }
        unfold rebuild_unboxed_binding. rewrite Hl.
        intros Hho.
        apply (rv_alloc M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ fields ls); try assumption.
        -- apply alloc_entries_MH;
             [ intros z Hz; apply Hdh;
               exact (rebuild_named_vars (ue_env enu) x
                        (Prim (Unary (Box_number bn)) [c]) z Hz)
             | ].
           apply alloc_entries_MM; [ | exact Hentries ].
           cbn [rebuild_named]. destruct (field_used sol _ _); cbn;
             [ rewrite (not_changed_rewrite sol changed _ c Hnc) | ];
             reflexivity.
        -- intros q0 args0 Hq0; cbn [rebuild_named] in Hq0;
             destruct (field_used _ _ _); discriminate Hq0.
        -- exact (IHrv Hho).
      * (* An alias of an unboxed variable. *)
        cbn [rebuild_named rewrite_simple].
        unfold kind_of_variable in Hyused |- *.
        cbn [env_kinds kinds_env] in Hyused.
        rewrite (ci_kinds _ _ _ Hci), Hyused.
        unfold rebuild_unboxed_binding.
        destruct (bind_fields_pairs fields fields_y
                    (rebuild_expr_u true F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed ffu changed types
                       (ubind_variables enu [(x, Value)]) body)
                    Hflat)
          as (pairs & Hentries & Hl).
        cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hl.
        intros Hho.
        apply (rv_alias M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x y fields fields_y pairs);
          try assumption; [ | exact (IHrv Hho) ].
        rewrite fields_of_MH by (apply Hdh; left; reflexivity).
        unfold no_changed in Hnc.
        cbn [named_simples forallb not_changed] in Hnc.
        unfold changed_name in Hnc. rewrite fields_of_M'.
        destruct (changed_of_node changed (Node_variable y));
          [ cbn in Hnc; discriminate Hnc | exact Hy ].
      * (* The load of a field unboxed in turn. *)
        cbn [rebuild_named]. unfold rebuild_unboxed_binding, load_unboxed_field.
        cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hny.
        destruct (bind_fields_pairs fields nested
                    (rebuild_expr_u true F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed ffu changed types
                       (ubind_variables enu [(x, Value)]) body)
                    Halike)
          as (pairs & Hentries & Hl).
        rewrite Hl.
        intros Hho.
        apply (rv_load M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x _ (Field_block (Z.to_nat i) Value)
                 (rewrite_simple sol (ue_env enu) (Var y)) y fields fy nested
                 pairs); try assumption.
        -- reflexivity.
        -- simpl. destruct (is_var_used sol y _); [ left; reflexivity | ].
           right. eexists. reflexivity.
        -- rewrite fields_of_MH by (apply Hdh; left; reflexivity).
           unfold no_changed in Hnc.
           cbn [named_simples forallb not_changed] in Hnc.
           unfold changed_name in Hnc. rewrite fields_of_M'.
           destruct (changed_of_node changed (Node_variable y));
             [ cbn in Hnc; discriminate Hnc | exact Hy ].
        -- exact (keyed_lookup_in field_eqb field_eqb_decides _ _ fy Hny).
        -- exact (IHrv Hho).
    + (* The reads of the new slots of an unboxed value. *)
      unfold unboxed_slot_read_ok, slot_read_field in Hslot.
      apply andb_true_iff in Hslot as [Hk Hslot].
      apply kind_eqb_eq in Hk. subst kind.
      destruct (field_read d) as [[f arg] | ] eqn:Hfr; [ | discriminate Hslot ].
      destruct f as [ | w | | | | | | | ]; try discriminate Hslot.
      destruct arg as [y | | ]; try discriminate Hslot.
      destruct (fields_of unboxed y) eqn:Hyf; [ discriminate Hslot | ].
      unfold changed_name in Hslot.
      destruct (changed_of_node changed (Node_variable y)) as [r | ] eqn:Hyc;
        [ | discriminate Hslot ].
      destruct (Keyed.lookup field_eqb (Field_value_slot w) (cr_fields r))
        as [[sl | nested] | ] eqn:Hl; try discriminate Hslot.
      cbn [option_map] in Hslot.
      apply andb_true_iff in Hslot as [Hne Halike].
      unfold fields_alike in Halike.
      destruct (unboxed_field_pairs Value (Unboxed fields) (Unboxed nested))
        as [pairs | ] eqn:Hp; [ | discriminate Halike ].
      assert (Hyfr : fresh y)
        by (apply Hdf; destruct (field_read_slot d w (Var y) Hfr)
              as [-> | (fs & ->)]; left; reflexivity).
      destruct (field_read_slot d w (Var y) Hfr) as [-> | (fs & ->)];
        cbn beta iota;
        (destruct (is_dead_var sol x Value); [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x Value); [ | exact IHrv ]);
        cbn iota; unfold rebuild_unboxed_binding, load_unboxed_field;
        cbn [unboxed_of changed_of];
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y);
        rewrite Hyf, Hyc, Hl, Hp;
        intros Hho;
        (eapply rv_proj_unboxed; [ exact HxM2 | exact HxCH | exact Hxh
                                 | exact HxF2 | reflexivity | | | | exact Hp
                                 | exact (IHrv Hho) ]);
        [ cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl)
        | cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl) ].
  - (* A changed variable: a set whose representation changes. *)
    destruct d as [ | | | slot decls vs | | | ]; try discriminate Hbind.
    unfold changed_set_ok in Hbind.
    apply andb_true_iff in Hbind as [Hbind Hfields].
    apply andb_true_iff in Hbind as [Hbind Hdist].
    apply andb_true_iff in Hbind as [Hbind Hproj].
    apply andb_true_iff in Hbind as [Hbind Hlk].
    apply andb_true_iff in Hbind as [Hk Hslot].
    apply kind_eqb_eq in Hk. subst kind.
    apply Pos.eqb_eq in Hslot. subst slot.
    apply option_code_eqb_eq in Hlk.
    destruct (projections_of_set x (Closure_of_set (cr_current r) decls vs)
                body)
      eqn:Hp; [ | discriminate Hproj ].
    cbn [existsb orb]. rewrite Hun. cbn [is_none negb orb].
    destruct (is_dead_var sol x Value); [ intros _; apply rv_invalid | ].
    destruct (is_var_used sol x Value); [ | exact IHrv ].
    unfold rebuild_set_u. rewrite Hxc. cbn [rebuild_set].
    change (rename_function_slot r (cr_current r)) with (current_slot r).
    assert (Hvz : ∀ z, z ∈ variables_in_slots vs -> fresh z)
      by (intros z Hz; apply Hdf; exact Hz).
    destruct (changed_slots F sol unboxed changed en (ue_env enu) x r vs
                Hfields Hvz)
      as [Heq Hok].
    rewrite Heq.
    assert (Hvsh : oks (fun z => lookup z held = None)
                     (variables_in_slots
                        (rebuild_value_slots sol en
                           (set_closure_nodes F (Node_variable x)) vs)))
      by (intros z Hz; apply Hdh; exact (rebuild_value_slots_vars _ _ _ z Hz)).
    intros Hho.
    rewrite <- (new_slots_MH MM held r _ Hvsh).
    apply rv_set.
    + rewrite (CHf_var unboxed changed x Hxf). exact Hxc.
    + exact Hlk.
    + exact (set_fields_MH MM CH held r _ Hvsh Hok).
    + rewrite (new_slots_MH MM held r _ Hvsh).
      unfold new_slots. rewrite (new_slots_keys unboxed changed _ _ Hok).
      apply distinct_NoDup. exact Hdist.
    + exact (IHrv Hho).
  - (* A plain variable. *)
    assert (Hplainx : plain_variable MM x = true).
    { rewrite plain_variable_M', Hxc, andb_true_r. unfold plain_variable.
      rewrite Hxf. unfold Keyed.is_bound. unfold fields_of in Hx.
      rewrite Hx. reflexivity. }
    assert (Hplainx2 : plain_variable M2 x = true)
      by exact (plain_variable_M2 x Hxh Hplainx).
    apply orb_true_iff in Hbind as [Hbind | Hslot];
      [ apply orb_true_iff in Hbind as [Hb | Hset] | ].
    + (* A simple, a primitive, or a read of an unboxed name. *)
      apply andb_true_iff in Hb as [Hpb Hnc].
      pose proof (strong_plain_binding unboxed x kind d Hpb Hdf) as Hpb'.
      destruct (plain_binding_cases sol unboxed x kind d Hpb')
        as [Hnp | (p & y & f & fs & -> & Hread & Hreads & Hnamed & Hy
                   & Hkindc)].
      * destruct d as [s | p args | | | | | ];
          try (cbn in Hnp; discriminate Hnp);
          cbn beta iota;
          (destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ]);
          (destruct (is_var_used sol x kind); [ | exact IHrv ]);
          cbn iota;
          rewrite (rebuild_let_u_plain_c sol unboxed changed (ue_env enu) x
                     kind _ _ Hnp Hnc);
          intros Hho;
          (apply rv_let; [ exact Hplainx2 | | | exact (IHrv Hho) ]);
          try (rewrite named_plain_MH;
               [ apply named_plain_rebuilt;
                 exact (named_plain_MM unboxed changed _ Hnp Hnc)
               | intros z Hz; apply Hdh;
                 exact (rebuild_named_vars _ x _ z Hz) ]);
          apply rebuild_named_not_heap;
          eapply FlambdaReaperFlowProofs.named_edges_not_heap;
          exact Hnamed_edges.
      * cbn beta iota.
        destruct (is_dead_var sol x kind) eqn:Hdead;
          [ intros _; apply rv_invalid | ].
        destruct (is_var_used sol x kind) eqn:Hused; [ | exact IHrv ].
        cbn iota. rewrite (Hnamed (ue_env enu)).
        assert (Hacc : g_accessor (graph_of_facts F) (Node_variable x) f
                         (Node_variable y)).
        { clear -Hread Hnamed_edges.
          destruct p; try discriminate Hread; simpl in Hread;
            injection Hread as <-; exact (proj1 (proj2 Hnamed_edges)). }
        destruct (reads_found x y kind f fs Hx Hy Hacc
                    (read_block_like p y f Hread) Hdead Hused Hkindc)
          as (v & Hv).
        unfold rebuild_let_u.
        assert (Hfr : field_read (Prim (Unary p) [Var y]) = Some (f, Var y))
          by (clear -Hread; destruct p; try discriminate Hread; exact Hread).
        rewrite Hfr. cbn [unboxed_of].
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y).
        rewrite Hy, Hv.
        intros Hho.
        apply (rv_read M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) CV KS
                 DK D x kind
                 (Prim (Unary p) [rewrite_simple sol (ue_env enu) (Var y)]) f
                 (rewrite_simple sol (ue_env enu) (Var y)) y v fs).
        -- exact Hplainx2.
        -- apply Hreads.
        -- simpl. destruct (is_var_used sol y _); [ left; reflexivity | ].
           right. eexists. reflexivity.
        -- rewrite fields_of_MH by (apply Hdh; left; reflexivity).
           rewrite fields_of_M'. unfold no_changed in Hnc.
           cbn [named_simples forallb not_changed] in Hnc.
           unfold changed_name in Hnc.
           destruct (changed_of_node changed (Node_variable y));
             [ cbn in Hnc; discriminate Hnc | exact Hy ].
        -- exact (keyed_lookup_in field_eqb field_eqb_decides f _ fs Hv).
        -- exact (IHrv Hho).
    + (* A set of closures that does not change. *)
      destruct d as [ | | | slot decls vs | | | ]; try discriminate Hset.
      unfold plain_set_ok in Hset. apply andb_true_iff in Hset as [Hvs Hproj].
      destruct (projections_of_set x (Closure_of_set slot decls vs) body)
        eqn:Hp; [ | discriminate Hproj ].
      cbn [existsb orb]. rewrite Hun. cbn [is_none negb orb].
      destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ].
      destruct (is_var_used sol x kind); [ | exact IHrv ].
      unfold rebuild_set_u. rewrite Hxc. cbn [rebuild_set].
      destruct (rebuild_value_slots_c sol unboxed changed en (ue_env enu)
                  (set_closure_nodes F (Node_variable x)) vs
                  (eq_sym (ci_kinds _ _ _ Hci)) Hvs Hdf)
        as [Heq Hplain].
      rewrite Heq. intros Hho.
      apply rv_plain_set; [ exact Hplainx2 | | exact (IHrv Hho) ].
      apply slots_plain_M2; [ | exact Hplain ].
      intros z Hz. apply Hdh. exact Hz.
    + (* A read of a new slot. *)
      unfold plain_slot_read_ok, slot_read_field in Hslot.
      destruct (field_read d) as [[f arg] | ] eqn:Hfr; [ | discriminate Hslot ].
      destruct f as [ | w | | | | | | | ]; try discriminate Hslot.
      destruct arg as [y | | ]; try discriminate Hslot.
      destruct (fields_of unboxed y) eqn:Hyf; [ discriminate Hslot | ].
      unfold changed_name in Hslot.
      destruct (changed_of_node changed (Node_variable y)) as [r | ] eqn:Hyc;
        [ | discriminate Hslot ].
      destruct (Keyed.lookup field_eqb (Field_value_slot w) (cr_fields r))
        as [[sl | nested] | ] eqn:Hl; try discriminate Hslot.
      assert (Hyfr : fresh y)
        by (apply Hdf; destruct (field_read_slot d w (Var y) Hfr)
              as [-> | (fs & ->)]; left; reflexivity).
      destruct (field_read_slot d w (Var y) Hfr) as [-> | (fs & ->)];
        cbn beta iota;
        (destruct (is_dead_var sol x kind); [ intros _; apply rv_invalid | ]);
        (destruct (is_var_used sol x kind); [ | exact IHrv ]);
        cbn iota; unfold rebuild_let_u; rewrite Hfr;
        cbn [unboxed_of changed_of];
        change (unboxed_of_node unboxed (Node_variable y))
          with (fields_of unboxed y);
        rewrite Hyf, Hyc, Hl;
        intros Hho;
        (eapply rv_proj; [ exact Hplainx2 | reflexivity | | | |
                           exact (IHrv Hho) ]);
        [ cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl)
        | cbn; destruct (is_var_used sol y _); [ left; reflexivity | ];
          right; eexists; reflexivity
        | rewrite (CHf_var unboxed changed y Hyfr); exact Hyc
        | exact (keyed_lookup_in field_eqb field_eqb_decides _ _ _ Hl) ].
Qed.


(* ------------------------------------------------------------------------ *)
(* The names of the first rebuild                                           *)
(* ------------------------------------------------------------------------ *)

(* The first rebuild of a term has the variables of the term and names of
   wrappers from [ff], and the continuations of the term and [ff]. *)
Lemma reprh_hoc_d :
  (∀ (e : expr) (kinds : finite_map flambda_kind)
     (C : finite_map (list decision * bool)),
     reprhd kinds C e = true -> held_out_of_code held held_conts e = true)
  ∧ (∀ (h : continuation_handler) (kinds : finite_map flambda_kind)
       (C : finite_map (list decision * bool)) (k : continuation)
       (ds : list decision),
       repr_handler_hd F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp held held_conts kinds C k ds
         h
       = true ->
       held_out_of_code_h held held_conts h = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH kinds C H. cbn [repr_expr_hd] in H.
    apply andb_true_iff in H as [_ H]. exact (IH _ _ H).
  - intros bindings body _ IH kinds C H. cbn [repr_expr_hd] in H.
    apply andb_true_iff in H as [H Hb]. apply andb_true_iff in H as [H Hk].
    apply andb_true_iff in H as [_ Hv].
    cbn [held_out_of_code]. rewrite Hv, Hk. exact (IH _ _ Hb).
  - intros k h body IHh IH kinds C H. cbn [repr_expr_hd] in H. cbv zeta in H.
    apply andb_true_iff in H as [Hh Hb]. cbn [held_out_of_code].
    apply andb_true_iff. split; [ exact (IHh _ _ _ _ Hh) | exact (IH _ _ Hb) ].
  - intros handlers body IHh IH kinds C H. cbn [repr_expr_hd] in H.
    cbv zeta in H. apply andb_true_iff in H as [Hh Hb].
    cbn [held_out_of_code]. apply andb_true_iff. split; [ | exact (IH _ _ Hb) ].
    apply forallb_forall. rewrite forallb_forall in Hh. intros [k h] Hin.
    exact (IHh k h Hin _ _ _ _ (Hh _ Hin)).
  - intros. reflexivity.
  - intros. reflexivity.
  - intros. reflexivity.
  - intros. reflexivity.
  - intros params md handler IH kinds C k ds H. cbn [repr_handler_hd] in H.
    apply andb_true_iff in H as [_ H]. exact (IH _ _ H).
Qed.

Definition rebuild_ok_vd (e : expr) : Prop :=
  ∀ (en : rebuild_env) (enu : unbox_env)
    (C : finite_map (list decision * bool)) (ctx : option code_id)
    (ce : finite_map (list node)),
    cinv C en enu -> reprhd (env_kinds en) C e = true -> names_ok unboxed e ->
    edges ctx ce e ->
    conts_ok ff ffu (continuations_of e) ->
    ∀ D : list continuation, dead_in D (live e) ->
    hoc (cc en e) -> RV D (cc en e) (uu enu e).

Lemma rebuild_rv_d
    (Hexact : field_used_exact is_local (graph_of_facts F) sol) :
  (∀ e : expr, rebuild_ok_vd e)
  ∧ (∀ h : continuation_handler,
       ∀ (en : rebuild_env) (enu : unbox_env)
         (C : finite_map (list decision * bool)) (ctx : option code_id)
         (ce : finite_map (list node)) (is_exn : bool) (k : continuation),
         cinv C en enu ->
         repr_handler_hd F sol cannot_change code_deps unit_code_ids codes
           unboxed changed my_closures nr up callp held held_conts
           (env_kinds en) C k (handler_decisions true sol unboxed is_exn h) h
         = true ->
         names_ok_h unboxed h ->
         FlambdaReaperFlowProofs.handler_edges (graph_of_facts F) noted deps
           cds kept_slots codes0 symbols True False ctx ce h ->
         conts_ok ff ffu (continuations_in_handler h) ->
         ∀ D : list continuation,
           dead_in D (live_conts_handler F sol code_deps codes h) ->
         ∀ dead_check : bool,
           held_out_of_code_h held held_conts
             (rebuild_handler_cc F sol cannot_change code_deps pdc
                unit_code_ids codes ff types en dead_check
                (handler_mask sol is_exn h) h)
           = true ->
           ∃ (ps : list variable) (md : handler_metadata) (hp hu : expr),
             rebuild_handler_cc F sol cannot_change code_deps pdc
               unit_code_ids codes ff types en dead_check (handler_mask sol
                 is_exn h)
               h
             = Handler ps md hp
             ∧ rebuild_handler_u true F sol cannot_change code_deps pdc
                 unit_code_ids codes unboxed ffu changed types enu dead_check
                 (handler_decisions true sol unboxed is_exn h) h
               = Handler ps md hu
             ∧ params_fit M2 CV (KS k) ps
             ∧ RV D hp hu).
Proof.
  pose proof (proj1 (rebuild_rr F sol cannot_change code_deps pdc
                       unit_code_ids codes unboxed changed my_closures ff ffu
                       noted deps cds kept_slots codes0 symbols is_local nr
                       types reach rem up callp sol_closed local_slots
                       fields_read reads_found callp_rebuilt))
    as Hold.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH en enu C ctx ce Hci Hrepr Hnames Hedges Hconts D
      HD.
    apply (let_rebuilt_v_d Hexact C en enu ctx ce x kind d body Hci Hrepr
             Hnames Hedges
             D).
    cbn [repr_expr_hd] in Hrepr. apply andb_true_iff in Hrepr as [_ Hbody].
    apply (IH (bind_variables en [(x, kind)]) (ubind_variables enu [(x, kind)])
             C ctx ce (cinv_bind C en enu _ Hci) Hbody).
    + intros z Hz. apply Hnames. right. apply in_or_app. right. exact Hz.
    + exact (proj2 Hedges).
    + exact Hconts.
    + exact HD.
  - (* Let_static *)
    intros bindings body IHcode IH en enu C ctx ce Hci Hrepr Hnames Hedges
      Hconts D HD Hho.
    cbn [repr_expr_hd] in Hrepr. apply andb_true_iff in Hrepr as [Hrepr Hbody].
    apply andb_true_iff in Hrepr as [Hrepr _].
    apply andb_true_iff in Hrepr as [Hbs _].
    destruct Hedges as [Hb_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HD.
    unfold cc_rebuild in Hho. rewrite cc_let_static in Hho |- *.
    rewrite u_let_static. cbn [held_out_of_code] in Hho.
    apply andb_true_iff in Hho as [Hho Hhob].
    apply andb_true_iff in Hho as [Hhov Hhok].
    apply rv_static.
    + apply (proj2 (proj2 (rr_lift MM CH CSf' (RCHf reach) (Wf ff ffu)
                              (REMf rem) held held_conts held_M))).
      * apply (bindings_rebuilt F sol cannot_change code_deps pdc
                 unit_code_ids codes unboxed changed my_closures ff ffu noted
                 deps cds kept_slots codes0 symbols nr types reach rem up callp
                 C en enu bindings); try assumption.
        -- intros id c _. exact (Hold (code_body c)).
        -- intros z Hz. apply Hnames, in_or_app. left. exact Hz.
        -- eapply conts_ok_incl; [ | exact Hconts ]. intros k Hk.
           apply in_or_app. left. exact Hk.
      * intros z Hz. unfold no_held in Hhov. rewrite forallb_forall in Hhov.
        exact (is_none_eq _ (Hhov z Hz)).
      * intros k Hk. rewrite forallb_forall in Hhok.
        exact (not_held_cont_out k (Hhok k Hk)).
    + apply (IH (bind_variables en []) (ubind_variables enu []) C ctx ce
               (cinv_bind C en enu [] Hci)).
      * exact Hbody.
      * intros z Hz. apply Hnames, in_or_app. right. exact Hz.
      * exact Hbody_edges.
      * eapply conts_ok_incl; [ | exact Hconts ]. intros k Hk.
        apply in_or_app. right. exact Hk.
      * eapply dead_in_incl; [ | exact HD ]. intros k Hk.
        apply in_or_app. right. exact Hk.
      * exact Hhob.
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH en enu C ctx ce Hci Hrepr Hnames Hedges Hconts D
      HD Hho.
    cbn [repr_expr_hd] in Hrepr. cbv zeta in Hrepr.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HD.
    apply andb_true_iff in Hrepr as [Hh Hbody].
    destruct Hedges as [Hh_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    set (is_exn := handler_is_exn_handler h) in *.
    set (ds := handler_decisions true sol unboxed is_exn h) in *.
    assert (Hfacts : map is_kept_decision ds = handler_mask sol is_exn h
                     ∧ forallb decided (normed ds) = true).
    { unfold ds. destruct h as [params md hb]. cbn [repr_handler_hd] in Hh.
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh Hdec].
      apply andb_true_iff in Hh as [Hlen _]. apply Nat.eqb_eq in Hlen.
      destruct (handler_params_c sol unboxed is_exn params md hb Hlen Hdec)
        as (_ & _ & Hkept).
      split; assumption. }
    destruct Hfacts as [Hkept Hdec].
    pose proof (cinv_conts C en enu [(k, ds)] Hci
                  (fun k0 ds0 (H : (k0, ds0) ∈ [(k, ds)]) =>
                     match H with
                     | or_introl Heq =>
                       eq_ind ds (fun d => forallb decided (normed d) = true)
                         Hdec ds0
                         (f_equal snd Heq)
                     | or_intror H' => match H' with end
                     end))
      as Hci'.
    cbn [map app] in Hci'. rewrite Hkept in Hci'.
    assert (Hcb : conts_ok ff ffu (continuations_of body))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H; right;
          apply in_or_app; right; exact H).
    assert (Hch : conts_ok ff ffu (continuations_in_handler h))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H; right;
          apply in_or_app; left; exact H).
    assert (HDh : dead_in D (live_conts_handler F sol code_deps codes h))
      by (eapply dead_in_incl; [ | exact HD ]; intros k0 H;
          apply in_or_app; left; exact H).
    unfold cc_rebuild in Hho. rewrite cc_let_cont in Hho. cbv zeta in Hho.
    fold is_exn in Hho.
    destruct (hoc_if _ _ _ _ Hho) as [Hhob Hhoh].
    pose proof (IH _ _ _ ctx ((k, FlambdaReaperTraversal.handler_params h)
                                :: ce) Hci' Hbody
                  (fun z H => Hnames z (in_or_app _ _ _ (or_intror H)))
                  Hbody_edges Hcb (without [k] D))
      as IHrv.
    assert (HDb : dead_in (without [k] D)
                    (live_conts F sol code_deps codes body)).
    { intros k0 Hk0 Hl. apply in_without_iff in Hk0 as [Hk0 Hne].
      apply (HD k0 Hk0). apply in_or_app. right. apply in_without_iff.
      split; assumption. }
    specialize (IHrv HDb Hhob).
    rewrite cc_let_cont, u_let_cont. cbv zeta. fold is_exn ds.
    destruct (proj1 (rv_shape M2 CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem)
                       CV KS DK) _ _ _ IHrv)
      as [Hfc _].
    match goal with
    | |- rv _ _ _ _ _ _ _ _ _ _
           (if among k (free_continuations_of_expr ?p) then _ else _)
           (if among k (free_continuations_of_expr ?q) then _ else _) =>
      destruct (among k (free_continuations_of_expr q)) eqn:Hku;
      [ assert (Hkc : among k (free_continuations_of_expr p) = true)
      | assert (Hnk : k ∉ free_continuations_of_expr q)
          by (intros Hin; apply among_In in Hin; rewrite Hin in Hku;
              discriminate Hku);
        destruct (among k (free_continuations_of_expr p)) ]
    end.
    + apply among_In. apply among_In in Hku.
      destruct (Hfc k Hku) as [Hin | Hin]; [ exact Hin | ].
      apply in_without_iff in Hin as [_ Hin]. exfalso. apply Hin.
      left. reflexivity.
    + rewrite Hkc.
      destruct (IHh en enu C ctx ce is_exn k Hci Hh
                  (fun z H => Hnames z (in_or_app _ _ _ (or_introl H)))
                  Hh_edges Hch D HDh true (Hhoh Hkc))
        as (ps & md & hp & hu & Hp & Hu & Hps & Hhrv).
      fold ds in Hu. rewrite Hp, Hu. apply rv_let_cont; assumption.
    + apply rv_let_cont_never; [ exact Hnk | ].
      exact (proj1 (rv_dead_shadow M2 CH CSf' (RCHf reach) (Wf ff ffu)
                      (REMf rem) CV KS DK D _ _ k IHrv Hnk)).
    + exact (proj2 (rv_dead_shadow M2 CH CSf' (RCHf reach) (Wf ff ffu)
                      (REMf rem) CV KS DK D _ _ k IHrv Hnk)).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH en enu C ctx ce Hci Hrepr Hnames Hedges
      Hconts Dd HDd Hho.
    cbn [repr_expr_hd] in Hrepr. cbv zeta in Hrepr.
    cbn [continuations_of] in Hconts. cbn [live_conts] in HDd.
    set (D' := without (map fst handlers) Dd).
    assert (Hcb : conts_ok ff ffu (continuations_of body))
      by (eapply conts_ok_incl; [ | exact Hconts ]; intros k0 H;
          apply in_or_app; right; exact H).
    assert (HD' : dead_in D'
                    (flat_map (fun '(_, h) =>
                                 live_conts_handler F sol code_deps codes h)
                       handlers
                     ++ live_conts F sol code_deps codes body)).
    { intros k0 Hk0 Hl. apply in_without_iff in Hk0 as [Hk0 Hne].
      apply (HDd k0 Hk0). apply in_without_iff. split; assumption. }
    assert (HDb : dead_in D' (live_conts F sol code_deps codes body))
      by (eapply dead_in_incl; [ | exact HD' ]; intros k0 H;
          apply in_or_app; right; exact H).
    apply andb_true_iff in Hrepr as [Hhs Hbody].
    rewrite forallb_forall in Hhs.
    destruct Hedges as [Hhs_edges Hbody_edges].
    unfold names_ok in Hnames. cbn [variables_of] in Hnames.
    set (D := map (fun '(k, h) =>
                     (k, handler_decisions true sol unboxed false h))
                handlers).
    assert (HC : map (fun '(k, h) =>
                        (k,
                         (normed (handler_decisions true sol unboxed false h),
                          true)))
                   handlers
                 = map (fun '(k, ds) => (k, (normed ds, true))) D)
      by (unfold D; rewrite map_map; apply map_ext; intros [k h];
          reflexivity).
    rewrite HC in Hhs, Hbody.
    assert (Hfacts : ∀ k h, (k, h) ∈ handlers ->
              map is_kept_decision (handler_decisions true sol unboxed false h)
              = handler_mask sol false h
              ∧ forallb decided
                  (normed (handler_decisions true sol unboxed false h))
                = true).
    { intros k [params md hb] Hin. specialize (Hhs _ Hin).
      cbn beta iota in Hhs. cbn [repr_handler_hd] in Hhs.
      apply andb_true_iff in Hhs as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh _].
      apply andb_true_iff in Hh as [Hh Hdec].
      apply andb_true_iff in Hh as [Hlen _]. apply Nat.eqb_eq in Hlen.
      destruct (handler_params_c sol unboxed false params md hb Hlen Hdec)
        as (_ & _ & Hkept).
      split; assumption. }
    assert (Hmasks : map (fun '(k, h) => (k, handler_mask sol false h))
                       handlers
                     = map (fun '(k, ds) => (k, map is_kept_decision ds)) D).
    { unfold D. rewrite map_map. apply map_ext_in. intros [k h] Hin.
      rewrite (proj1 (Hfacts k h Hin)). reflexivity. }
    assert (HD : ∀ k ds, (k, ds) ∈ D -> forallb decided (normed ds) = true).
    { intros k ds Hin. unfold D in Hin.
      apply in_map_iff in Hin as ([k' h] & Heq & Hin).
      injection Heq as <- <-. exact (proj2 (Hfacts k' h Hin)). }
    pose proof (cinv_conts C en enu D Hci HD) as Hci'.
    rewrite <- Hmasks in Hci'.
    set (C' := map (fun '(k, ds) => (k, (normed ds, true))) D ++ C) in *.
    set (en' := bind_continuations en
                  (map (fun '(k, h) => (k, handler_mask sol false h))
                     handlers)) in *.
    set (enu' := ubind_continuations enu D) in *.
    unfold cc_rebuild in Hho. rewrite cc_let_cont_rec in Hho. cbv zeta in Hho.
    fold en' in Hho. cbn [held_out_of_code] in Hho.
    apply andb_true_iff in Hho as [Hhoh Hhob].
    rewrite forallb_forall in Hhoh.
    pose proof (IH en' enu' C' ctx
                  (FlambdaReaperFlowProofs.rec_conts ce handlers) Hci' Hbody
                  (fun z H => Hnames z (in_or_app _ _ _ (or_intror H)))
                  Hbody_edges Hcb D' HDb Hhob)
      as IHrv.
    assert (Hhandlers :
      ∀ hs : list (continuation * continuation_handler),
        (∀ k h, (k, h) ∈ hs -> (k, h) ∈ handlers) ->
        RVh D'
          (map (fun '(k, h) =>
                  (k, rebuild_handler_cc F sol cannot_change code_deps pdc
                        unit_code_ids codes ff types en' false
                        (handler_mask sol false h) h))
             hs)
          (map (fun '(k, h) =>
                  (k, rebuild_handler_u true F sol cannot_change
                        code_deps pdc unit_code_ids codes unboxed ffu changed
                          types
                        enu' false (handler_decisions true sol unboxed false h)
                        h))
             hs)).
    { induction hs as [ | [k h] hs IHhs]; intros Hsub;
        [ apply rv_handlers_nil | ].
      assert (Hin : (k, h) ∈ handlers) by (apply Hsub; left; reflexivity).
      assert (Hhok : held_out_of_code_h held held_conts
                       (rebuild_handler_cc F sol cannot_change code_deps pdc
                          unit_code_ids codes ff types en' false
                          (handler_mask sol false h) h)
                     = true).
      { refine (Hhoh (k, _) _). apply in_map_iff. exists (k, h).
        split; [ reflexivity | exact Hin ]. }
      destruct (IHh k h Hin en' enu' C' ctx
                  (FlambdaReaperFlowProofs.rec_conts ce handlers) false k Hci'
                  (Hhs _ Hin))
        with (dead_check := false) (D := D')
        as (ps & md & hp & hu & Hp & Hu & Hps & Hhrv).
      { intros z Hz. apply Hnames, in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | exact Hz ]. }
      { exact (every_in _ _ (k, h) Hhs_edges Hin). }
      { eapply conts_ok_incl; [ | exact Hconts ]. intros k0 Hk0.
        apply in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | right; exact Hk0 ]. }
      { eapply dead_in_incl; [ | exact HD' ]. intros k0 Hk0.
        apply in_or_app. left. apply in_flat_map.
        exists (k, h). split; [ exact Hin | exact Hk0 ]. }
      { exact Hhok. }
      cbn [map]. rewrite Hp, Hu.
      apply rv_handlers_cons; [ exact Hps | exact Hhrv | ].
      apply IHhs. intros k' h' H'. apply Hsub. right. exact H'. }
    rewrite cc_let_cont_rec, u_let_cont_rec. cbv zeta. fold en'.
    fold D. fold enu'.
    apply rv_let_cont_rec;
      (rewrite map_map;
       replace (map (fun x => fst (let '(k, h) := x in _)) handlers)
         with (map fst handlers)
         by (apply map_ext; intros [k h]; reflexivity));
      [ apply Hhandlers; auto | exact IHrv ].
  - (* Apply *)
    intros ap en enu C ctx ce Hci Hrepr Hnames _ Hconts D HD _.
    cbn [repr_expr_hd] in Hrepr.
    apply andb_true_iff in Hrepr as [Hrepr Hcall].
    apply andb_true_iff in Hrepr as [Hrepr Hexn].
    apply andb_true_iff in Hrepr as [Hvars Hcont].
    cbn [continuations_of continuations_in_apply] in Hconts.
    pose proof (callp_rebuilt C en enu ap D Hci Hcall Hnames
                  (proj1 (Hconts _ (or_intror (or_introl eq_refl))))
                  (proj2 (Hconts _ (or_intror (or_introl eq_refl)))) HD)
      as Hrr.
    rewrite <- (app_nil_r D).
    apply (proj1 (rr_lift MM CH CSf' (RCHf reach) (Wf ff ffu) (REMf rem) held
                    held_conts held_M) D _ _ Hrr []).
    + intros z Hz. unfold cc_rebuild in Hz. cbn [rebuild_expr_cc] in Hz.
      destruct (proj1 (rebuild_apply_cc_names F sol cannot_change code_deps pdc
                         unit_code_ids codes ff types en ap) z Hz)
        as [Hin | Hge].
      * unfold no_held in Hvars. rewrite forallb_forall in Hvars.
        exact (is_none_eq _ (Hvars z Hin)).
      * destruct (lookup z held) as [shs | ] eqn:Hz'; [ | reflexivity ].
        exfalso. destruct (held_ok z shs Hz') as (_ & _ & _ & Hlt). lia.
    + intros k Hk. unfold cc_rebuild in Hk. cbn [rebuild_expr_cc] in Hk.
      destruct (proj2 (rebuild_apply_cc_names F sol cannot_change code_deps pdc
                         unit_code_ids codes ff types en ap) k Hk)
        as [-> | [-> | ->]].
      * split; [ exact (not_held_cont_out _ Hcont) | intros [] ].
      * split; [ exact (not_held_cont_out _ Hexn) | intros [] ].
      * split; [ intros Hin; exact (held_conts_ff ff Hin eq_refl)
               | intros [] ].
  - (* Apply_cont *)
    intros ac en enu C ctx ce Hci Hrepr Hnames _ _ D HD _.
    unfold cc_rebuild, u_rebuild. cbn [rebuild_expr_cc rebuild_expr_u].
    cbn [repr_expr_hd] in Hrepr.
    exact (apply_cont_rebuilt_v C en enu ac D Hci Hrepr Hnames HD).
  - (* Switch *)
    intros scrutinee arms en enu C ctx ce Hci Hrepr Hnames _ _ D HD _.
    cbn [repr_expr_hd] in Hrepr. apply andb_true_iff in Hrepr as [Hs Harms].
    apply andb_true_iff in Hs as [Hs Hsh].
    unfold cc_rebuild, u_rebuild. cbn [rebuild_expr_cc rebuild_expr_u].
    exact (switch_rebuilt_v C en enu scrutinee arms Hci Hs Hsh Harms Hnames D
             HD).
  - (* Invalid *)
    unfold rebuild_ok_vd. intros. apply rv_invalid.
  - (* Handler *)
    intros params md handler IH en enu C ctx ce is_exn k Hci Hrepr Hnames
      Hedges Hconts D HD dc Hho.
    cbn [repr_handler_hd] in Hrepr.
    apply andb_true_iff in Hrepr as [Hrepr Hbody].
    apply andb_true_iff in Hrepr as [Hrepr Hpf].
    apply andb_true_iff in Hrepr as [Hrepr Hps].
    apply andb_true_iff in Hrepr as [Hrepr Hdec].
    apply andb_true_iff in Hrepr as [Hlen _].
    apply Nat.eqb_eq in Hlen.
    destruct (handler_params_c sol unboxed is_exn params md handler Hlen Hdec)
      as (Hfst & Hsnd & Hkept).
    cbn [rebuild_handler_cc held_out_of_code_h] in Hho |- *.
    rewrite u_rebuild_handler_c. cbv zeta.
    rewrite (u_handler_metadata_decided sol unboxed types is_exn params md
               handler Hlen Hdec).
    rewrite Hfst.
    eexists _, _, _, _. split; [ reflexivity | split; [ reflexivity | ] ].
    unfold names_ok_h in Hnames. cbn [variables_in_handler] in Hnames.
    split.
    + apply params_fit_kept.
      * rewrite <- Hkept. exact Hpf.
      * apply filter_kept_forallb. apply forallb_forall. intros x Hx.
        apply (plain_c_var_M' unboxed changed x).
        -- exact (proj1 (forallb_forall _ params) Hps x Hx).
        -- apply Hnames, in_or_app. left. exact Hx.
    + revert Hho. destruct (dc && _); intros Hho; [ apply rv_invalid | ].
      apply (IH (bind_variables en (with_kinds params (hm_params_kinds md)))
               (ubind_variables enu (with_kinds params (hm_params_kinds md)))
               C ctx ce).
      * apply cinv_bind. exact Hci.
      * cbn [env_kinds bind_variables bind_variables_then].
        rewrite (with_kinds_combine params _ Hlen). exact Hbody.
      * intros z Hz. apply Hnames, in_or_app. right. exact Hz.
      * exact Hedges.
      * exact Hconts.
      * exact HD.
      * exact Hho.
Qed.

End RebuildsV.
