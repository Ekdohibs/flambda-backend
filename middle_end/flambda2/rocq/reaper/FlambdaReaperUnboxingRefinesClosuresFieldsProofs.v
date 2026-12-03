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

(* Changed closures held in fields: the relation of the values of the two
   runs of FlambdaReaperUnboxingRefinesClosuresSimProofs.v, where a plain
   name may hold, in the two runs, blocks whose fields differ; and the
   proof of FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v.

   The relation of the rebuilds asks a plain name to hold the same value
   in both runs ([env_rel]), and a changed name closures related by
   [crel_exact]. A block whose field holds a closure of a set that
   changes its representation holds, in the second run, the closure of
   the new representation: the two blocks differ, and a plain name that
   holds them is not related by equality. [vrel] relates such values:
   the same; closures of a set that changes, by [crel_exact] at its
   representation; or blocks of the same tag whose fields are so
   related, at any depth. [env_rel_v] is [env_rel_c] with the plain
   names related by [vrel]; it holds where [env_rel_c] does
   ([env_rel_c_v]).

   What the runs do with such values: a plain name or a changed name
   gives related values ([eval_plain_rel], [eval_changed_rel],
   [eval_args_rel]); a block made of them in both runs gives related
   blocks ([make_block_rel], [named_block_rel]); a load from related
   values gives related values or none in both ([block_load_rel],
   [named_load_rel]): from blocks, the fields at the same index; from
   closures, none in either. Related values have the same kind, are
   blocks or symbols alike, and are tagged immediates alike; a constant
   is related to itself only ([vrel_const]), so that a switch or an
   arithmetic primitive reads the same in both runs. A plain name, not
   changed, bound to related values keeps the environments related
   ([env_rel_v_bind]). Three steps follow: the [Let] of a block made of
   plain and changed names ([let_block_step_rel]), of a load from a plain
   name ([let_load_step_rel]) and of a plain or changed name
   ([let_simple_step_rel]), each a step of the first run answered by one
   of the second, the environments related by [env_rel_v] after, on the
   same heap.

   The example of FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v is
   proved by its runs ([refines_of_exits]: two states that exit alike
   refine one another).

   This is the first part of the route for changed closures held in
   fields; the relation of the rebuilds
   (FlambdaReaperUnboxingRefinesClosuresSimProofs.related) still relates
   plain names by equality, and the cases of the simulation that
   [env_rel_v] would take (every case that reads an environment) are not
   done. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec
  FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaHeapSpec
  FlambdaReaperGraphSpec
  FlambdaReaperRebuild FlambdaReaperRebuildSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperTraversal FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec.
From OxCamlFlambda2 Require FlambdaSemanticsProofs FlambdaReaperRebuildProofs.
Import ListNotations.

(* ======================================================================== *)
(* The relation of values                                                   *)
(* ======================================================================== *)

Section Values.

(* The representations of the sets that change. *)
Variable RP : closure_repr -> Prop.

(* The values of a plain name in the two runs: the same; a closure of a
   set that changes and the closure of the second run, as [crel_exact]
   relates them at its representation; or blocks of the same tag whose
   fields are so related. *)
Fixpoint vrel (v v' : value) {struct v} : Prop :=
  v = v'
  ∨ (∃ r : closure_repr, RP r ∧ crel_exact r v v')
  ∨ match v, v' with
    | Value_block tag fs, Value_block tag' fs' =>
      tag = tag' ∧ values_related (fun w w' => vrel w w') fs fs'
    | _, _ => False
    end.

(* Results related: both values, related, or neither. *)
Definition ovrel (o o' : option value) : Prop :=
  match o, o' with
  | Some v, Some v' => vrel v v'
  | None, None => True
  | _, _ => False
  end.

Lemma vrel_unfold (v v' : value) :
  vrel v v'
  <-> v = v'
      ∨ (∃ r : closure_repr, RP r ∧ crel_exact r v v')
      ∨ match v, v' with
        | Value_block tag fs, Value_block tag' fs' =>
          tag = tag' ∧ values_related (fun w w' => vrel w w') fs fs'
        | _, _ => False
        end.
Proof. destruct v; reflexivity. Qed.

Lemma vrel_refl (v : value) : vrel v v.
Proof. destruct v; left; reflexivity. Qed.

Lemma ovrel_refl (o : option value) : ovrel o o.
Proof. destruct o; [ apply vrel_refl | exact I ]. Qed.

Lemma values_related_refl (l : list value) : values_related vrel l l.
Proof.
  induction l as [ | v l IH]; [ exact I | ]. split; [ apply vrel_refl | ].
  exact IH.
Qed.

Lemma values_related_length (R : value -> value -> Prop) :
  ∀ l l' : list value, values_related R l l' -> length l = length l'.
Proof.
  induction l as [ | v l IH]; intros [ | v' l'] H; try destruct H;
    [ reflexivity | ].
  cbn [length]. f_equal. apply IH. assumption.
Qed.

Lemma values_related_nth (R : value -> value -> Prop) :
  ∀ (l l' : list value) (n : nat),
    values_related R l l' ->
    match nth_error l n, nth_error l' n with
    | Some v, Some v' => R v v'
    | None, None => True
    | _, _ => False
    end.
Proof.
  induction l as [ | v l IH]; intros [ | v' l'] n H.
  - destruct n; exact I.
  - destruct H.
  - destruct H.
  - destruct H as [Hv H]. destruct n as [ | n]; [ exact Hv | ].
    cbn [nth_error]. exact (IH l' n H).
Qed.

(* The closures that [crel_exact] relates. *)
Lemma crel_exact_closures (r : closure_repr) (v v' : value) :
  crel_exact r v v' ->
  ∃ (decls decls' : list (function_slot * code_id))
    (vs vs' : list (value_slot * value)),
    v = Value_closure_of_set (cr_current r) decls vs
    ∧ v' = Value_closure_of_set (current_slot r) decls' vs'.
Proof.
  intros (_ & decls & vs & vs' & -> & -> & _).
  exists decls, (rename_function_decls r decls), vs, vs'.
  split; reflexivity.
Qed.

(* What the primitives read of a value, alike for related values: the
   kind, whether it is bound if it is a symbol, whether it is a tagged
   immediate. *)
Lemma vrel_kind (v v' : value) :
  vrel v v' -> kind_of_value v = kind_of_value v'.
Proof.
  destruct v as [c | | | | tag fs | | | | ];
    intros [-> | [(r & _ & Hc) | H]]; try reflexivity;
    try (destruct (crel_exact_closures r _ _ Hc)
           as (? & ? & ? & ? & Hv & ->);
         discriminate Hv);
    try (destruct v'; try destruct H; reflexivity).
  destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & _ & ->).
  reflexivity.
Qed.

Lemma vrel_bound (S : static_env) (v v' : value) :
  vrel v v' -> bound_if_symbol S v = bound_if_symbol S v'.
Proof.
  intros H. apply vrel_unfold in H.
  destruct H as [-> | [(r & _ & Hc) | H]]; [ reflexivity | | ].
  - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & ->).
    reflexivity.
  - destruct v; try destruct H. destruct v'; try destruct H. reflexivity.
Qed.

Lemma vrel_tagged (v v' : value) :
  vrel v v' -> is_tagged_immediate v = is_tagged_immediate v'.
Proof.
  intros H. apply vrel_unfold in H.
  destruct H as [-> | [(r & _ & Hc) | H]]; [ reflexivity | | ].
  - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & ->).
    reflexivity.
  - destruct v; try destruct H. destruct v'; try destruct H. reflexivity.
Qed.

(* What a load sees of related values: blocks of the same tag with
   related fields, or nothing in either. *)
Lemma vrel_block_of (S : static_env) (v v' : value) :
  vrel v v' ->
  match block_of S v, block_of S v' with
  | Some (tag, fs), Some (tag', fs') =>
    tag = tag' ∧ values_related vrel fs fs'
  | None, None => True
  | _, _ => False
  end.
Proof.
  intros H. apply vrel_unfold in H.
  destruct H as [-> | [(r & _ & Hc) | H]].
  - destruct (block_of S v') as [[tag fs] | ]; [ | exact I ].
    split; [ reflexivity | apply values_related_refl ].
  - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & ->).
    exact I.
  - destruct v; try (exfalso; exact H).
    destruct v'; try (exfalso; exact H).
    cbn [block_of]. exact H.
Qed.

(* A load from related values. *)
Lemma block_load_rel (S : static_env) (kind : block_access_kind)
    (field : Z) (v v' : value) :
  vrel v v' ->
  ovrel (eval_block_load S kind field v) (eval_block_load S kind field v').
Proof.
  intros H. pose proof (vrel_block_of S v v' H) as Hb.
  destruct kind as [tag size field_kind]. cbn [eval_block_load].
  destruct (block_of S v) as [[t fs] | ], (block_of S v') as [[t' fs'] | ];
    try (exfalso; exact Hb); cbn; [ | exact I ].
  destruct Hb as [<- Hfs].
  rewrite <- (values_related_length _ _ _ Hfs).
  destruct (known_is tag t && known_is size (Z.of_nat (length fs))
            && (0 <=? field)%Z);
    [ | exact I ].
  pose proof (values_related_nth _ fs fs' (Z.to_nat field) Hfs) as Hn.
  destruct (nth_error fs (Z.to_nat field)) as [w | ],
    (nth_error fs' (Z.to_nat field)) as [w' | ];
    try destruct Hn; cbn; [ | exact I ].
  rewrite (vrel_kind w w' Hn), (vrel_tagged w w' Hn).
  destruct field_kind;
    [ destruct (kind_eqb (kind_of_value w') Value)
    | destruct (is_tagged_immediate w') ]; cbn; first [ exact Hn | exact I ].
Qed.

(* A block made of related values. *)
Lemma make_block_rel (S : static_env) (tag : Z) :
  ∀ vs vs' : list value,
    values_related vrel vs vs' ->
    ovrel (eval_variadic_primitive S (Make_block (Block_kind_values tag)) vs)
      (eval_variadic_primitive S (Make_block (Block_kind_values tag)) vs').
Proof.
  intros vs vs' H. cbn [eval_variadic_primitive].
  assert (Hk : forallb (fun v => kind_eqb (kind_of_value v) Value) vs
               = forallb (fun v => kind_eqb (kind_of_value v) Value) vs'
               ∧ forallb (bound_if_symbol S) vs
                 = forallb (bound_if_symbol S) vs').
  { revert vs' H. induction vs as [ | v vs IH]; intros [ | v' vs'] H;
      try (exfalso; exact H); [ split; reflexivity | ].
    destruct H as [Hv H].
    destruct (IH vs' H) as [Hk Hs]. cbn [forallb].
    rewrite (vrel_kind v v' Hv), (vrel_bound S v v' Hv), Hk, Hs.
    split; reflexivity. }
  destruct Hk as [-> ->].
  destruct (forallb (fun v => kind_eqb (kind_of_value v) Value) vs'
            && forallb (bound_if_symbol S) vs');
    [ | exact I ].
  right. right. split; [ reflexivity | exact H ].
Qed.

(* ======================================================================== *)
(* The environments                                                         *)
(* ======================================================================== *)

Variable M : list (node * unboxed_fields).
Variable CH : variable -> option closure_repr.
Hypothesis CH_RP : ∀ (x : variable) (r : closure_repr), CH x = Some r -> RP r.

(* [env_rel_c] with the plain names related by [vrel]. *)
Definition env_rel_v (vars vars' : env) : Prop :=
  (∀ z : variable,
     plain_variable M z = true -> ovrel (lookup z vars) (lookup z vars'))
  ∧ (∀ (x : variable) (fields : unboxed_fields) (w : value),
       fields_of M x = Some fields -> lookup x vars = Some w ->
       fields_hold vars' fields w)
  ∧ ∀ (x : variable) (r : closure_repr) (w : value),
      CH x = Some r -> lookup x vars = Some w ->
      ∃ w' : value, lookup x vars' = Some w' ∧ crel_exact r w w'.

Lemma env_rel_c_v (vars vars' : env) :
  env_rel_c M CH vars vars' -> env_rel_v vars vars'.
Proof.
  intros ((Hplain & Hfields) & Hch). split; [ | split; assumption ].
  intros z Hz. rewrite (Hplain z Hz). apply ovrel_refl.
Qed.

(* A plain simple gives related values in the two runs. *)
Lemma eval_plain_rel (vars vars' : env) (s : simple) :
  env_rel_v vars vars' -> plain_simple M s = true ->
  ovrel (eval_simple vars s) (eval_simple vars' s).
Proof.
  intros (Hplain & _ & _) Hs.
  destruct s as [x | sym | c]; cbn [eval_simple plain_simple] in *;
    [ exact (Hplain x Hs) | apply vrel_refl | apply vrel_refl ].
Qed.

(* A changed name gives related values in the two runs. *)
Lemma eval_changed_rel (vars vars' : env) (x : variable) (r : closure_repr)
    (w : value) :
  env_rel_v vars vars' -> CH x = Some r -> lookup x vars = Some w ->
  ∃ w' : value, lookup x vars' = Some w' ∧ vrel w w'.
Proof.
  intros (_ & _ & Hch) Hr Hw.
  destruct (Hch x r w Hr Hw) as (w' & Hw' & Hc).
  exists w'. split; [ exact Hw' | ].
  apply vrel_unfold. right. left.
  exists r. split; [ exact (CH_RP x r Hr) | exact Hc ].
Qed.

(* Arguments, each plain or changed, give related values in the two
   runs. *)
Lemma eval_args_rel (vars vars' : env) :
  env_rel_v vars vars' ->
  ∀ (args : list simple) (vs : list value),
    (∀ s : simple, s ∈ args ->
       plain_simple M s = true
       ∨ ∃ (x : variable) (r : closure_repr), s = Var x ∧ CH x = Some r) ->
    eval_simples vars args = Some vs ->
    ∃ vs' : list value,
      eval_simples vars' args = Some vs' ∧ values_related vrel vs vs'.
Proof.
  intros Henv. induction args as [ | s args IH]; intros vs Hargs Hvs.
  - cbn [eval_simples] in Hvs. injection Hvs as <-.
    exists []. split; [ reflexivity | exact I ].
  - cbn [eval_simples] in Hvs |- *.
    destruct (eval_simple vars s) as [v | ] eqn:Hv; [ | discriminate Hvs ].
    destruct (eval_simples vars args) as [vs0 | ] eqn:Hvs0;
      [ | discriminate Hvs ].
    injection Hvs as <-.
    destruct (IH vs0 (fun s' Hs' => Hargs s' (or_intror Hs')) eq_refl)
      as (vs0' & Hvs0' & Hrel).
    rewrite Hvs0'.
    assert (Hs : ∃ v', eval_simple vars' s = Some v' ∧ vrel v v').
    { destruct (Hargs s (or_introl eq_refl)) as [Hp | (x & r & -> & Hr)].
      - pose proof (eval_plain_rel vars vars' s Henv Hp) as Ho.
        rewrite Hv in Ho.
        destruct (eval_simple vars' s) as [v' | ]; [ | destruct Ho ].
        exists v'. split; [ reflexivity | exact Ho ].
      - cbn [eval_simple] in Hv |- *.
        exact (eval_changed_rel vars vars' x r v Henv Hr Hv). }
    destruct Hs as (v' & -> & Hvv).
    exists (v' :: vs0'). split; [ reflexivity | split; assumption ].
Qed.

(* Binding a plain name, not changed, to related values. *)
Lemma env_rel_v_bind (vars vars' : env) (x : variable) (w w' : value) :
  env_rel_v vars vars' -> plain_variable M x = true -> CH x = None ->
  vrel w w' ->
  env_rel_v ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros (Hplain & Hfields & Hch) Hx Hcx Hw. split; [ | split ].
  - intros z Hz. rewrite !lookup_cons. destruct (Pos.eqb z x);
      [ exact Hw | exact (Hplain z Hz) ].
  - intros y fields w0 Hy Hlookup p v k Hp.
    rewrite lookup_other in Hlookup
      by (intros ->; exact (plain_not_unboxed M x fields Hx Hy)).
    destruct (Hfields y fields w0 Hy Hlookup p v k Hp)
      as (w1 & Hw1 & Hv & Hk).
    exists w1. split; [ exact Hw1 | split; [ | exact Hk ] ].
    rewrite lookup_other; [ exact Hv | ]. intros ->.
    apply plain_variable_iff in Hx as [_ Hx].
    pose proof (field_variables_in M y fields x Hy
                  (upath_leaf_in fields p x k Hp)) as Hfv.
    apply among_In in Hfv. rewrite Hfv in Hx. discriminate.
  - intros y r w0 Hy Hl.
    assert (Hne : y <> x)
      by (intros ->; rewrite Hcx in Hy; discriminate Hy).
    rewrite lookup_other in Hl |- * by exact Hne. exact (Hch y r w0 Hy Hl).
Qed.

(* A block made of plain and changed names, in both runs. *)
Lemma named_block_rel (S : static_env) (vars vars' : env) (tag : Z)
    (args : list simple) (w : value) :
  env_rel_v vars vars' ->
  (∀ s : simple, s ∈ args ->
     plain_simple M s = true
     ∨ ∃ (x : variable) (r : closure_repr), s = Var x ∧ CH x = Some r) ->
  eval_named S vars (Prim (Variadic (Make_block (Block_kind_values tag))) args)
  = Some w ->
  ∃ w' : value,
    eval_named S vars'
      (Prim (Variadic (Make_block (Block_kind_values tag))) args)
    = Some w'
    ∧ vrel w w'.
Proof.
  intros Henv Hargs H. cbn [eval_named] in H |- *.
  destruct (eval_simples vars args) as [vs | ] eqn:Hvs;
    [ | discriminate H ].
  destruct (eval_args_rel vars vars' Henv args vs Hargs Hvs)
    as (vs' & Hvs' & Hrel).
  rewrite Hvs'. cbn [eval_prim] in H |- *.
  pose proof (make_block_rel S tag vs vs' Hrel) as Ho. rewrite H in Ho.
  destruct (eval_variadic_primitive S (Make_block (Block_kind_values tag))
              vs')
    as [w' | ]; [ | destruct Ho ].
  exists w'. split; [ reflexivity | exact Ho ].
Qed.

(* A load from a plain name, in both runs. *)
Lemma named_load_rel (S : static_env) (vars vars' : env)
    (kind : block_access_kind) (mut : mutability) (field : Z) (x : variable)
    (w : value) :
  env_rel_v vars vars' -> plain_variable M x = true ->
  eval_named S vars (Prim (Unary (Block_load kind mut field)) [Var x])
  = Some w ->
  ∃ w' : value,
    eval_named S vars' (Prim (Unary (Block_load kind mut field)) [Var x])
    = Some w'
    ∧ vrel w w'.
Proof.
  intros (Hplain & _ & _) Hx H. cbn [eval_named eval_simples eval_simple] in *.
  pose proof (Hplain x Hx) as Ho.
  destruct (lookup x vars) as [v | ], (lookup x vars') as [v' | ];
    try destruct Ho; try discriminate H.
  cbn [eval_prim eval_unary_primitive] in H |- *.
  pose proof (block_load_rel S kind field v v' Ho) as Hl. rewrite H in Hl.
  destruct (eval_block_load S kind field v') as [w' | ]; [ | destruct Hl ].
  exists w'. split; [ reflexivity | exact Hl ].
Qed.

(* ======================================================================== *)
(* Two steps                                                                *)
(* ======================================================================== *)

Lemma vrel_argument_bound (S : static_env) (h : heap) (v v' : value) :
  vrel v v' -> argument_bound S h v = argument_bound S h v'.
Proof.
  intros H. apply vrel_unfold in H.
  destruct H as [-> | [(r & _ & Hc) | H]]; [ reflexivity | | ].
  - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & ->).
    reflexivity.
  - destruct v; try destruct H. destruct v'; try destruct H. reflexivity.
Qed.

Lemma forallb_argument_bound_rel (S : static_env) (h : heap) :
  ∀ vs vs' : list value,
    values_related vrel vs vs' ->
    forallb (argument_bound S h) vs = forallb (argument_bound S h) vs'.
Proof.
  induction vs as [ | v vs IH]; intros [ | v' vs'] H;
    try (exfalso; exact H); [ reflexivity | ].
  destruct H as [Hv H]. cbn [forallb].
  rewrite (vrel_argument_bound S h v v' Hv), (IH vs' H). reflexivity.
Qed.

(* The [Let] of a block made of plain and changed names: a step of the
   first run is answered by one of the second, to the body, the name
   bound to related blocks. *)
Lemma let_block_step_rel (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (tag : Z) (args : list simple)
    (body body' : expr) (vars vars' : env) (conts conts' : cont_env)
    (s1 : state) :
  env_rel_v vars vars' -> plain_variable M x = true -> CH x = None ->
  (∀ s : simple, s ∈ args ->
     plain_simple M s = true
     ∨ ∃ (y : variable) (r : closure_repr), s = Var y ∧ CH y = Some r) ->
  step
    (State
       (Let x kind (Prim (Variadic (Make_block (Block_kind_values tag))) args)
          body)
       vars conts S hp rd)
  = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step
        (State
           (Let x kind
              (Prim (Variadic (Make_block (Block_kind_values tag))) args)
              body')
           vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_v ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hx Hcx Hargs Hstep.
  cbn [step exec_named] in Hstep |- *.
  destruct (eval_simples vars args) as [vs | ] eqn:Hvs;
    [ | discriminate Hstep ].
  destruct (eval_args_rel vars vars' Henv args vs Hargs Hvs)
    as (vs' & Hvs' & Hrel).
  rewrite Hvs'. cbv beta iota in Hstep |- *.
  unfold exec_prim in Hstep |- *.
  rewrite <- (forallb_argument_bound_rel S hp vs vs' Hrel).
  destruct (forallb (argument_bound S hp) vs); [ | discriminate Hstep ].
  cbn [exec_bound_prim eval_prim] in Hstep |- *.
  pose proof (make_block_rel S tag vs vs' Hrel) as Ho.
  destruct (eval_variadic_primitive S (Make_block (Block_kind_values tag))
              vs)
    as [w | ]; [ | discriminate Hstep ].
  destruct (eval_variadic_primitive S (Make_block (Block_kind_values tag))
              vs')
    as [w' | ]; [ | destruct Ho ].
  cbv beta iota in Hstep |- *.
  rewrite <- (vrel_kind w w' Ho).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  exact (env_rel_v_bind vars vars' x w w' Henv Hx Hcx Ho).
Qed.

(* The [Let] of a load from a plain name: as for a block. *)
Lemma let_load_step_rel (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (bk : block_access_kind)
    (mut : mutability) (field : Z) (y : variable) (body body' : expr)
    (vars vars' : env) (conts conts' : cont_env) (s1 : state) :
  env_rel_v vars vars' -> plain_variable M x = true -> CH x = None ->
  plain_variable M y = true ->
  step
    (State (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body)
       vars conts S hp rd)
  = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step
        (State
           (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body')
           vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_v ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hx Hcx Hy Hstep. pose proof (proj1 Henv y Hy) as Ho.
  cbn [step exec_named eval_simples eval_simple] in Hstep |- *.
  destruct (lookup y vars) as [v | ]; [ | discriminate Hstep ].
  destruct (lookup y vars') as [v' | ]; [ | destruct Ho ].
  cbv beta iota in Hstep |- *.
  assert (Hw : ∃ w w' : value,
             exec_prim S hp (Unary (Block_load bk mut field)) [v]
             = Some (w, hp)
             ∧ exec_prim S hp (Unary (Block_load bk mut field)) [v']
               = Some (w', hp)
             ∧ vrel w w').
  { destruct (exec_prim S hp (Unary (Block_load bk mut field)) [v])
      as [[w hp1] | ] eqn:He; [ | discriminate Hstep ].
    pose proof Ho as Ho'. apply vrel_unfold in Ho'.
    destruct Ho' as [<- | [(r & _ & Hc) | Hb]].
    - assert (Hhp : hp1 = hp).
      { unfold exec_prim in He.
        destruct (forallb (argument_bound S hp) [v]); [ | discriminate He ].
        destruct v; cbn [exec_bound_prim] in He;
          try (destruct (eval_prim S _ _); [ | discriminate He ];
               injection He as _ <-; reflexivity).
        destruct (lookup l hp); [ | discriminate He ].
        destruct (exec_unary_on_cell _ _ _); [ | discriminate He ].
        injection He as _ <-. reflexivity. }
      subst hp1. exists w, w. split; [ reflexivity | split; [ exact He | ] ].
      apply vrel_refl.
    - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & ->).
      exfalso. unfold exec_prim in He. cbn in He.
      assert (Hn : ∀ sl d vs0,
                 eval_prim S (Unary (Block_load bk mut field))
                   [Value_closure_of_set sl d vs0]
                 = None)
        by (intros; destruct bk; reflexivity).
      rewrite Hn in He. cbv beta iota in He. discriminate He.
    - destruct v; try destruct Hb. destruct v'; try destruct Hb.
      pose proof (block_load_rel S bk field _ _ Ho) as Hl.
      unfold exec_prim in He |- *. cbn [forallb argument_bound andb] in He |- *.
      cbn [exec_bound_prim eval_prim eval_unary_primitive] in He |- *.
      destruct (eval_block_load S bk field (Value_block tag fields))
        as [w0 | ]; [ | discriminate He ].
      injection He as -> ->.
      destruct (eval_block_load S bk field (Value_block tag0 fields0))
        as [w' | ]; [ | destruct Hl ].
      exists w, w'.
      split; [ reflexivity | split; [ reflexivity | exact Hl ] ]. }
  destruct Hw as (w & w' & He & He' & Hww).
  rewrite He in Hstep. rewrite He'. cbv beta iota in Hstep |- *.
  rewrite <- (vrel_kind w w' Hww).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  exact (env_rel_v_bind vars vars' x w w' Henv Hx Hcx Hww).
Qed.

(* A constant is related to itself only: what a switch or an arithmetic
   primitive reads of a value is the same in both runs. *)
Lemma vrel_const (c : const) (v' : value) :
  vrel (Value_const c) v' -> v' = Value_const c.
Proof.
  intros [<- | [(r & _ & Hc) | []]]; [ reflexivity | ].
  destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & Hv & _).
  discriminate Hv.
Qed.

(* The [Let] of a plain or changed name: as for a block. *)
Lemma let_simple_step_rel (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (s : simple) (body body' : expr)
    (vars vars' : env) (conts conts' : cont_env) (s1 : state) :
  env_rel_v vars vars' -> plain_variable M x = true -> CH x = None ->
  plain_simple M s = true
  ∨ (∃ (y : variable) (r : closure_repr), s = Var y ∧ CH y = Some r) ->
  step (State (Let x kind (Simple s) body) vars conts S hp rd) = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step (State (Let x kind (Simple s) body') vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_v ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hx Hcx Hs Hstep.
  cbn [step exec_named eval_named] in Hstep |- *.
  destruct (eval_simple vars s) as [w | ] eqn:Hw; [ | discriminate Hstep ].
  assert (Hw' : ∃ w', eval_simple vars' s = Some w' ∧ vrel w w').
  { assert (Hargs :
      ∀ s0 : simple, s0 ∈ [s] ->
        plain_simple M s0 = true
        ∨ ∃ (y : variable) (r : closure_repr), s0 = Var y ∧ CH y = Some r)
      by (intros s0 [<- | []]; exact Hs).
    destruct (eval_args_rel vars vars' Henv [s] [w] Hargs
                ltac:(cbn [eval_simples]; rewrite Hw; reflexivity))
      as (vs' & Hvs' & Hrel).
    cbn [eval_simples] in Hvs'.
    destruct (eval_simple vars' s) as [w' | ]; [ | discriminate Hvs' ].
    injection Hvs' as <-. exists w'. split; [ reflexivity | apply Hrel ]. }
  destruct Hw' as (w' & -> & Hww). cbv beta iota in Hstep |- *.
  rewrite <- (vrel_kind w w' Hww).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  exact (env_rel_v_bind vars vars' x w w' Henv Hx Hcx Hww).
Qed.

End Values.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* Two states that exit alike refine one another. *)
Lemma refines_of_exits (s s' : state) (k : continuation) (vs : list value)
    (hp : heap) :
  behaves s (Exits k vs hp) -> behaves s' (Exits k vs hp) -> refines s s'.
Proof.
  intros Hs Hs'. split.
  - intros k0 vs0 hp0 H.
    pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _ Hs H) as E.
    injection E as <- <- <-. exact Hs'.
  - intros b _ H.
    pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _ H Hs') as E.
    subst b. left. exact Hs.
Qed.

Import FlambdaReaperUnboxing.Examples FieldsExample.

(* The example: its premises computed, its runs computed, and the
   refinements of the runs. *)
Theorem repr_fields_example : repr_fields_example_statement.
Proof.
  assert (Hunit :
    behaves (State unit_expr [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap))
    by (exists 30; try exists no_reads; vm_compute; reflexivity).
  assert (Hfirst :
    behaves
      (State (first_rebuild Auto interface unit_expr tables [] true) [] []
         empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap))
    by (exists 30; try exists no_reads; vm_compute; reflexivity).
  assert (Hrebuilt :
    behaves (State rebuilt [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap))
    by (exists 30; try exists no_reads; vm_compute; reflexivity).
  do 4 (split; [ vm_compute; reflexivity | ]).
  split; [ exact Hunit | ]. split; [ exact Hfirst | ].
  split; [ exact Hrebuilt | ].
  split; [ exact (refines_of_exits _ _ _ _ _ Hfirst Hrebuilt) | ].
  apply FlambdaReaperRebuildProofs.refines_observably_of_refines.
  exact (refines_of_exits _ _ _ _ _ Hunit Hrebuilt).
Qed.
